#!/usr/bin/env python3
"""T6 Experiment Explorer — run 폴더의 결과 파일을 읽기만 해서 검증용 대시보드(HTML 한 파일)를 만든다.

.venv-st/bin/python experiments/fittwin/explorer/build_explorer.py --run mid_yt_theta --data data/influencers/mid_yt \
    --demo data/influencers/mid_yt/demo.json --old-run mid_yt

출력 (로컬 전용, gitignore): experiments/runs/fittwin/<run>/explorer/index.html (자료를 안에 담음), data.json
원칙
  - 실험 코드·결과 파일은 바꾸지 않는다 (읽기만).
  - 값마다 출처: 파일(로그·결과 파일로 확인) / 캐시(LLM 캐시 파일로 확인) / 재계산(코드를 불러 다시 계산, 저장값과 대조) / 코드 추론
  - 실명(real_names.json 의 값)은 모든 문자열에서 '[실명 가림]' 으로 바꾼다.
  - LLM 프롬프트·원시 응답은 experiments/.cache (scripts/llm.py 가 남김)에서 찾는다. 같은 요청 본문을 다시 만들어
    해시가 맞는 캐시 파일이 있으면 '캐시 확인', 없으면 '캐시 없음'.
"""
import argparse, csv, datetime, glob, hashlib, json, os, re, subprocess, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
sys.path.insert(0, FT)
from ftcommon import run_dir, read_json, read_jsonl, T6_PARAMS, STANCES, POL2STANCE, split_for, parse_json  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402

ROOT = os.path.abspath(os.path.join(FT, "..", ".."))
CACHE = os.path.join(ROOT, "experiments", ".cache")
MASK = "[실명 가림]"

LLM_CONDS_ORDER = ["B0-인구", "B1-RAG", "B1-RAG+분포", "B2-원문", "G3-실명"]
CALC_CONDS_ORDER = ["MAJ", "O1", "O2-HB", "O3"]
EXTRA_CONDS = ["O2-simprior", "O2-HB-all", "O2-HB-Vsigned", "O2-HB-Vonly", "O2-HB-Aonly", "O2-HB-flat", "O2-pol",
               "O3-noV", "O3-noC", "O3-noAC", "O3-L3mu", "O3-V4"]                    # v3 (12/04) 제거 실험

# 요청서 v2 의 '보고된 결과' 표 (12/03 PR #10 반영 전 코드, run mid_yt) — 그대로 옮김
REPORTED_V2 = {
    "MAJ": (0.276, 0.706, "683/0/0", "+0.027 [+0.004, +0.050]"),
    "B1-RAG": (0.318, 0.419, "258/418/7", "−0.015 [−0.063, +0.028]"),
    "B2-원문": (0.284, 0.335, "163/511/9", "+0.019 [−0.031, +0.070]"),
    "B0-인구": (0.312, 0.426, "287/391/5", "−0.009 [−0.055, +0.035]"),
    "G3-실명": (0.208, 0.265, "100/580/3", "+0.095 [+0.052, +0.136]"),
    "O1": (0.291, 0.470, "373/307/3", "+0.012 [−0.015, +0.039]"),
    "O2-HB": (0.303, 0.622, "577/104/2", ""),
}


def rel(p):
    return os.path.relpath(p, ROOT)


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa
        return ""


def mtime(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds") if os.path.exists(p) else None


def finfo(p):
    if not os.path.exists(p):
        return {"path": rel(p), "exists": False}
    n = None
    if p.endswith((".jsonl", ".csv", ".md", ".log")):
        with open(p, encoding="utf-8", errors="replace") as f:
            n = sum(1 for _ in f)
    return {"path": rel(p), "exists": True, "bytes": os.path.getsize(p), "mtime": mtime(p), "lines": n}


def prf(rows, gold):
    out = {}
    for k in STANCES:
        tp = sum(r["pred"] == k and gold[r["mention_id"]] == k for r in rows)
        fp = sum(r["pred"] == k and gold[r["mention_id"]] != k for r in rows)
        fn = sum(r["pred"] != k and gold[r["mention_id"]] == k for r in rows)
        out[k] = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
                  "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}
    return out


def confusion(rows, gold):
    return [[sum(gold[r["mention_id"]] == g and r["pred"] == p for r in rows) for p in STANCES] for g in STANCES]


def parse_md_table(path):
    """eval_t6.md / baselines_t6.md 의 첫 표에서 조건 → (macro-F1, 정확도)."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        if line.startswith("## ") and out:                     # 첫 표(전체)만
            break
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|", line)
        if m and m.group(1) not in out:
            out[m.group(1)] = {"n": int(m.group(2)), "f1": float(m.group(3)), "acc": float(m.group(4))}
    return out


def body_hash(system, user, model="deepseek-chat", max_tokens=200):
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
    return hashlib.sha256(json.dumps([body, 0], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, help="자료 폴더 (utterances.jsonl, persons.json)")
    ap.add_argument("--demo", default="", help="B0-인구 소개 JSON (baselines_t6.py --demo 와 같은 파일)")
    ap.add_argument("--old-run", default="", help="요청서 v2 보고 표를 만든 이전 run (대조용)")
    ap.add_argument("--rag-cond", default="", help="Holdout 에 쓴 B1-RAG+분포 조건 이름 (예: B1-RAG+분포@16). 비우면 예측 파일에서 찾음")
    ap.add_argument("--ref", default="O2-HB", help="비교 기준 조건 (기준 − 각 조건 부트스트랩). 12/07: 주 조건 O3 run 이면 --ref O3")
    ap.add_argument("--skip-recompute", action="store_true", help="O1·O2-HB 재계산(HB 적합 약 1분) 건너뛰기")
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = os.path.join(ROOT, a.data) if not os.path.isabs(a.data) else a.data
    out_dir = os.path.join(d, "explorer")
    os.makedirs(out_dir, exist_ok=True)

    real = read_json(os.path.join(os.path.dirname(ddir.rstrip("/")), "real_names.json"))
    real_vals = sorted({v for v in real.values() if isinstance(v, str) and v.strip()}, key=len, reverse=True)

    def mask(x):
        if isinstance(x, str):
            for v in real_vals:
                x = x.replace(v, MASK)
            return x
        if isinstance(x, list):
            return [mask(v) for v in x]
        if isinstance(x, dict):
            return {k: mask(v) for k, v in x.items()}
        return x

    # ---------- 실행 버전 ----------
    params_p = os.path.join(d, "params_t6.json")
    tuned = read_json(params_p) if os.path.exists(params_p) else None
    meta = {
        "run": a.run, "run_dir": rel(d), "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "--short", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_head_subject": git("log", "-1", "--format=%s"), "git_head_date": git("log", "-1", "--format=%ci"),
        "code_dirty": [l for l in git("status", "--porcelain", "--", "experiments/fittwin").splitlines() if l and not l.startswith("??")],
        "eval_mtime": mtime(os.path.join(d, "eval_t6.md")), "baselines_mtime": mtime(os.path.join(d, "baselines_t6.md")),
        "params_default": T6_PARAMS, "params_tuned": tuned,
        "eval_header": [l.rstrip() for l in open(os.path.join(d, "eval_t6.md"), encoding="utf-8")][:6],
        "data_dir": rel(ddir),
    }
    meta["git_log_fittwin"] = git("log", "-8", "--format=%h %ci %s", "--", "experiments/fittwin").splitlines()
    meta["eval_used_tuned"] = any("개발 구간에서 정함" in l for l in meta["eval_header"])   # 평가가 실제로 개발 구간 θ 로 돌았나

    # ---------- 질의·정답 ----------
    rows_csv = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows_csv}
    from graph import load_maps
    from eval_t6 import make_queries
    classes, amap = load_maps(d)
    graph = read_json(os.path.join(d, "graph.json"))
    boxes = graph["boxes"]
    persons_all = sorted({b["holder"] for b in boxes})
    qobj = {q["id"]: q for q in make_queries(d, set(persons_all), amap, classes)}   # 재계산 (eval_t6 와 같은 함수)
    from assign import load_book
    book = load_book(d)[0]
    cname = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    queries = []
    for r in rows_csv:
        q = qobj.get(r["질의 ID"], {})
        queries.append({
            "id": r["질의 ID"], "person": r["사람"], "question": r.get("질문") or "", "topic": r["대상"], "kind": r["종류"],
            "domain": r["도메인"], "unseen": r["처음 보는 대상"] == "예", "own_ev": r.get("본인 근거", ""), "gold": r["정답"],
            "gold_tags": r.get("정답 의견 꼬리표", ""), "gold_ops": r.get("정답 의견 (범주 방향·감성)", ""),
            "evidence": q.get("evidence") or [], "polarity": q.get("polarity"), "trigger": q.get("trigger"),
            "requery_ok": bool(q) and POL2STANCE.get(q.get("polarity")) == r["정답"],
        })
    qids = [q["id"] for q in queries]

    # ---------- 예측 ----------
    preds = defaultdict(dict)
    pred_files = {}
    for fn in ["predictions_t6.jsonl", "predictions_t6_baselines.jsonl"]:
        p = os.path.join(d, fn)
        for x in read_jsonl(p):
            preds[x["cond"]][x["mention_id"]] = x
            pred_files.setdefault(x["cond"], rel(p))
    rag2 = a.rag_cond or next((c for c in preds if c.startswith("B1-RAG+분포")), "")
    llm_conds = [c for c in ["B0-인구", "B1-RAG", rag2, "B2-원문", "G3-실명"] if c and c in preds]
    main_conds = ["MAJ"] + llm_conds + [c for c in ["O1", "O2-HB", "O3"] if c in preds]
    if a.ref not in preds:
        raise SystemExit(f"--ref {a.ref} 의 예측이 없습니다")
    meta["ref"] = a.ref
    extra = [c for c in EXTRA_CONDS if c in preds]
    all_conds = main_conds + extra

    def rows_of(c):
        return [preds[c][i] for i in qids if i in preds[c]]

    # ---------- 지표 (metrics.py 를 그대로 불러 재계산) ----------
    run_md = {**parse_md_table(os.path.join(d, "eval_t6.md")), **parse_md_table(os.path.join(d, "baselines_t6.md"))}
    metrics = {}
    for c in all_conds:
        rs = rows_of(c)
        s = summarize(rs, gold)
        bt = None if c == a.ref else paired_bootstrap(rows_of(a.ref), rs, gold)
        metrics[c] = {
            "n": s["n"], "n_expected": len(qids), "macro_f1": s["macro_f1_all"], "acc": s["acc_all"], "coverage": s["coverage"],
            "dist": [sum(r["pred"] == k for r in rs) for k in STANCES], "prf": prf(rs, gold), "confusion": confusion(rs, gold),
            "boot": list(bt) if bt else None, "file": pred_files.get(c),
            "run_md": run_md.get(c), "match_run_md": (abs(run_md[c]["f1"] - s["macro_f1_all"]) < 6e-4 and abs(run_md[c]["acc"] - s["acc_all"]) < 6e-4) if c in run_md else None,
            "kind": "LLM" if c in llm_conds else "계산형",
            "theta": ((tuned or {}).get("theta_by_cond", {}).get(c, (tuned or {}).get("theta", T6_PARAMS["theta"])) if meta["eval_used_tuned"] else T6_PARAMS["theta"]) if c not in llm_conds + ["MAJ"] else None,
        }
    unseen_ids = {q["id"] for q in queries if q["unseen"]}
    for c in all_conds:
        rs = [r for r in rows_of(c) if r["mention_id"] in unseen_ids]
        s = summarize(rs, gold)
        metrics[c]["unseen"] = {"n": s["n"], "macro_f1": s["macro_f1_all"], "acc": s["acc_all"]}
    by_person = {}
    for p in persons_all:
        ids = {q["id"] for q in queries if q["person"] == p}
        by_person[p] = {c: (lambda s: {"n": s["n"], "macro_f1": s["macro_f1_all"], "acc": s["acc_all"]})(
            summarize([r for r in rows_of(c) if r["mention_id"] in ids], gold)) for c in all_conds}

    # 요청서 v2 보고 표 ↔ 이전 run 재계산
    old = None
    if a.old_run:
        od = run_dir(a.old_run)
        orows = list(csv.DictReader(open(os.path.join(od, "eval_t6_rows.csv"), encoding="utf-8-sig")))
        ogold = {r["질의 ID"]: r["정답"] for r in orows}
        op = defaultdict(list)
        for fn in ["predictions_t6.jsonl", "predictions_t6_baselines.jsonl"]:
            for x in read_jsonl(os.path.join(od, fn)):
                op[x["cond"]].append(x)
        old = {"run": a.old_run, "run_dir": rel(od), "eval_mtime": mtime(os.path.join(od, "eval_t6.md")), "rows": {}}
        for c, (f1, acc, dist, bs) in REPORTED_V2.items():
            rs = op.get(c, [])
            s = summarize(rs, ogold) if rs else None
            bt = paired_bootstrap(op["O2-HB"], rs, ogold) if rs and c != "O2-HB" else None
            rd = "/".join(str(sum(r["pred"] == k for r in rs)) for k in STANCES)
            old["rows"][c] = {"reported": {"f1": f1, "acc": acc, "dist": dist, "boot": bs},
                              "recomputed": {"f1": s["macro_f1_all"], "acc": s["acc_all"], "dist": rd, "n": s["n"],
                                             "boot": list(bt) if bt else None} if s else None,
                              "match": bool(s) and abs(s["macro_f1_all"] - f1) < 6e-4 and abs(s["acc_all"] - acc) < 6e-4 and rd == dist}

    # ---------- 발화·상자 ----------
    utts = {}
    for u in read_jsonl(os.path.join(ddir, "utterances.jsonl")):
        utts[u["utt_id"]] = {"person": u["person"], "date": u["date"], "video": u.get("video_id"), "split": split_for(u),
                             "sponsored": bool(u.get("sponsored")), "text": u["text"]}
    for x in read_jsonl(os.path.join(d, "extract_holdout.jsonl")):
        utts.setdefault(x["utt_id"], {"person": x["person"], "date": x["date"], "video": x.get("video_id"), "split": "Holdout",
                                      "sponsored": False, "text": x["text"]})
    hold_ext = {x["utt_id"]: x["ext"] for x in read_jsonl(os.path.join(d, "extract_holdout.jsonl"))}
    bx = {b["id"]: {"holder": b["holder"], "topic": b["topic"], "kind": b["kind"], "domain": b["domain"], "polarity": b["polarity"],
                    "date": b.get("date"), "evidence": b.get("evidence") or [], "A_cat": b.get("A_cat"),
                    "opinions": [{"tag": o.get("tag"), "cat": o.get("cat"), "dir": o.get("dir"), "sentiment": o.get("sentiment")}
                                 for o in b.get("opinions") or []]} for b in boxes}

    # ---------- LLM 조건: 요청 본문 재구성 → 캐시 확인 ----------
    import baselines_t6 as B
    persons = read_json(os.path.join(ddir, "persons.json"))
    demo = read_json(os.path.join(ROOT, a.demo) if a.demo and not os.path.isabs(a.demo) else a.demo) if a.demo else {p: persons[p].get("intro", "") for p in persons}
    pseud = {p: persons[p].get("pseudonym") or p for p in persons}
    train = {p: sorted([u for u in read_jsonl(os.path.join(ddir, "utterances.jsonl")) if u["person"] == p and split_for(u) == "Train" and not u.get("sponsored")],
                       key=lambda u: (u["date"], u.get("t_start") or 0)) for p in persons}
    dist_line = {}
    for p in persons:
        st = [POL2STANCE[b["polarity"]] for b in boxes if b["holder"] == p and b["polarity"] in POL2STANCE]
        if st:
            dist_line[p] = f"[이 인물의 예전 입장 분포 — 학습 구간 입장 {len(st)}개]\n" + " · ".join(f"{k} {sum(x == k for x in st) / len(st):.0%}" for k in STANCES)
    kof = lambda c: int(c.split("@")[1]) if "@" in c else 8
    rag_conds = [c for c in llm_conds if c.startswith("B1-RAG")]
    rag_rank = {}
    if rag_conds:
        from ftcommon import sim_matrix
        kmax = max(kof(c) for c in rag_conds)
        for p in train:
            qs = [r for r in rows_csv if r["사람"] == p]
            S = sim_matrix([f"{r['대상']} ({r['종류']})" for r in qs], [u["text"] for u in train[p]], "Explorer B1 검색 재계산")
            for i, r in enumerate(qs):
                top = S[i].argsort()[::-1][:max(kmax, 16)]
                rag_rank[r["질의 ID"]] = [(train[p][j]["utt_id"], round(float(S[i][j]), 4)) for j in top]

    def person_block(c, r):
        p = r["사람"]
        base = c.split("@")[0]
        if base in ("B1-RAG", "B1-RAG+분포"):
            ex = [f"- ({utts[u]['date']}) {utts[u]['text']}" for u, _ in rag_rank[r["질의 ID"]][:kof(c)]]
            blk = f"이름: {pseud[p]}\n\n[이 인물이 예전에 한 말 — 대상과 가까운 발췌]\n" + "\n".join(ex)
            return blk + (f"\n\n{dist_line[p]}" if base == "B1-RAG+분포" else "")
        if c == "B2-원문":
            return f"이름: {pseud[p]}\n\n[이 인물이 예전에 한 말 — 학습 구간 원문 전체]\n" + "\n".join(f"- ({u['date']}) {u['text']}" for u in train[p])
        if c == "B0-인구":
            return f"이름: {pseud[p]}\n소개: {demo.get(p, '')}"
        if c == "G3-실명":
            return f"이름: {real[p]} (한국 유튜버)"
        raise ValueError(c)

    meta["templates"] = {"SYSTEM": B.SYSTEM, "USER": B.USER, "source": "experiments/fittwin/baselines_t6.py (SYSTEM, USER)",
                         "settings": "deepseek-chat · temperature 0 · max_tokens 200 · seed 0 · JSON 모드 (baselines_t6.py ask())",
                         "fallback": "응답 JSON 의 stance 가 지지·조건부·거절이 아니거나 JSON 해석에 실패하면 '조건부' (baselines_t6.py ask())"}
    systems, calls, cache_stats = {}, {}, {}
    for c in llm_conds:
        st = Counter()
        calls[c] = {}
        for r in rows_csv:
            x = preds[c].get(r["질의 ID"])
            if not x:
                continue
            system = B.SYSTEM.format(person=person_block(c, r))
            user = B.USER.format(topic=r["대상"], kind=r["종류"], domain=r["도메인"])
            h = body_hash(system, user)
            cp = os.path.join(CACHE, h + ".json")
            rec = {"hash": h, "cache": rel(cp), "cached": os.path.exists(cp), "user": user}
            if rec["cached"]:
                # 동시에 같은 캐시 파일을 쓴 경우 뒤에 찌꺼기가 붙을 수 있어 앞의 JSON 하나만 읽는다
                cj = json.JSONDecoder().raw_decode(open(cp, encoding="utf-8").read())[0]
                sys_text = cj["body"]["messages"][0]["content"]
                rec.update({"raw": cj["text"], "model": cj["meta"].get("model"), "tokens_in": cj["meta"].get("tokens_in"),
                            "tokens_out": cj["meta"].get("tokens_out"), "ts": cj["meta"].get("ts"),
                            "temperature": cj["body"].get("temperature"), "max_tokens": cj["body"].get("max_tokens"),
                            "json_mode": "response_format" in cj["body"]})
                st["캐시 확인"] += 1
            else:
                sys_text = system
                rec["raw"] = x.get("raw")                                            # 새 실행이면 예측 파일에 원시 응답이 있음
                st["캐시 없음"] += 1
            sid = hashlib.sha1(sys_text.encode()).hexdigest()[:12]
            systems.setdefault(sid, sys_text)
            rec["system_id"] = sid
            raw = rec.get("raw")
            j = parse_json(raw) if raw else None
            s = (j or {}).get("stance") if isinstance(j, dict) else None
            rec["parsed"] = s
            rec["parse_ok"] = s in STANCES if raw is not None else None
            rec["fallback"] = raw is not None and s not in STANCES                   # 해석 실패 → '조건부' 로 바뀐 경우
            rec["pred_matches_raw"] = (x["pred"] == (s if s in STANCES else "조건부")) if raw is not None else None
            if c.startswith("B1-RAG"):
                k = kof(c)
                rec["rag"] = [{"utt": u, "score": sc, "rank": i + 1, "in_prompt": i < k and f"({utts[u]['date']}) {utts[u]['text']}" in sys_text}
                              for i, (u, sc) in enumerate(rag_rank[r["질의 ID"]][:max(k, 8) + 4])]
            st["해석 실패"] += bool(rec["fallback"])
            st["예측=응답"] += bool(rec["pred_matches_raw"])
            calls[c][r["질의 ID"]] = rec
        cache_stats[c] = dict(st)

    # ---------- O1 · O2-HB 재계산 (infer_t6 를 그대로 불러서) ----------
    trace = {}
    recompute = {"done": False}
    if not a.skip_recompute:
        from infer_t6 import Twin, TextSim
        P = dict(T6_PARAMS)
        if tuned:
            P["theta"] = tuned["theta"]
        hbo = {"draws": 1000, "tune": 1000, "chains": 2, "seed": 0}
        qlist = list(qobj.values())
        ts = TextSim([x for b in boxes + qlist for x in (b["topic"], b["kind"])])
        tw = Twin(boxes, P, ts, "cat", hb_opts=hbo)
        um = Counter()
        for q in queries:
            trace[q["id"]] = {}
            for c in ["O1", "O2-HB"]:
                borrow = c != "O1"
                p, topic, kind, dom = q["person"], q["topic"], q["kind"], q["domain"]
                cand = []
                for b, f, dd, _ in tw.items:                                         # votes() 와 같은 순서로 의견 후보
                    if not borrow and b["holder"] != p:
                        continue
                    rr = tw.rel(topic, kind, dom, b)
                    if rr > 0:
                        cand.append((b, f, dd, rr))
                n_all = len(cand)
                near = P["rel"]["kind"]
                dropped = 0
                if tw.backoff and sum(x[3] >= near for x in cand) >= P.get("near_min", 3):
                    keep = [x for x in cand if x[3] >= near]
                    dropped = len(cand) - len(keep)
                    cand = keep
                ops = [{"box": b["id"], "holder": b["holder"], "cat": f, "dir": dd, "rel": rr,
                        "sim": 1.0 if b["holder"] == p else round(tw.sim(p, b["holder"], dom), 4),
                        "w": round(rr * (1.0 if b["holder"] == p else tw.sim(p, b["holder"], dom)), 4)} for b, f, dd, rr in cand]
                pi, m, borrowed, _ = tw.votes(p, topic, kind, dom, borrow)
                r = tw.predict(p, topic, kind, dom, c)
                feats = []
                for f, w in sorted(pi.items(), key=lambda t: -t[1]):
                    bh, n, prior, kap = tw.beta(p, f, dom, "own" if c == "O1" else "hb")
                    feats.append({"cat": f, "name": cname.get(f, ""), "pi": round(w, 4), "m": round(m[f], 4),
                                  "beta": None if bh is None else round(bh, 4), "n": n, "prior": round(prior, 4), "kappa": round(kap, 4),
                                  "contrib": None if bh is None else round(w * m[f] * bh, 4)})
                saved = preds[c].get(q["id"], {})
                ok = saved.get("U") is not None and abs(saved["U"] - r["U"]) < 1e-3
                um[(c, ok)] += 1
                trace[q["id"]][c] = {"ops": sorted(ops, key=lambda o: -o["w"])[:40], "n_ops": len(ops), "n_candidates": n_all,
                                     "dropped_far": dropped, "pi_sum": round(sum(pi.values()), 4), "borrowed": round(borrowed, 4),
                                     "feats": feats, "U_re": r["U"], "c_re": r["c"], "U_match": ok}
        recompute = {"done": True, "U_match": {f"{c} {'일치' if ok else '불일치'}": v for (c, ok), v in um.items()}}

    # ---------- 사람 유사도 · HB ----------
    def read_csv(fn):
        p = os.path.join(d, fn)
        return list(csv.DictReader(open(p, encoding="utf-8-sig"))) if os.path.exists(p) else []
    sim_rows, hb_rows = read_csv("sim_t6.csv"), read_csv("hb_taste.csv")

    # ---------- 개발 구간 조정 ----------
    def read_text(fn):
        p = os.path.join(d, fn)
        return open(p, encoding="utf-8").read() if os.path.exists(p) else None
    dev = {"tune_md": read_text("tune_t6.md"), "baselines_dev_md": read_text("baselines_t6_dev.md"), "params": tuned,
           "files": [finfo(os.path.join(d, f)) for f in ["extract_dev.jsonl", "tune_t6_rows.csv", "tune_t6.md", "params_t6.json",
                                                          "predictions_t6_dev.jsonl", "predictions_t6_baselines_dev.jsonl", "baselines_t6_dev.md"]]}

    # ---------- 이유 평가 (reason_t6.py 결과, 있으면) ----------
    reason = None
    if os.path.exists(os.path.join(d, "reason_t6_rows.csv")):
        amap_all = read_json(os.path.join(d, "assign.json")).get("map", {})
        rasg = read_json(os.path.join(d, "reason_assign.json")) if os.path.exists(os.path.join(d, "reason_assign.json")) else {"gold": {}, "reason": {}}
        def lk(dom, t):
            return amap_all.get(dom, {}).get(t) or rasg.get("gold", {}).get(dom, {}).get(t) or rasg.get("reason", {}).get(dom, {}).get(t) or {}
        qdom = {q["id"]: q["domain"] for q in queries}
        rpar = read_json(os.path.join(d, "reason_params.json")) if os.path.exists(os.path.join(d, "reason_params.json")) else {}
        keep = {f"{c}@{v['value']}": c for c, v in rpar.items() if isinstance(v, dict) and c.endswith("-문장")}   # 온톨로지 문장: 고른 k 만
        vb = {}
        if os.path.exists(os.path.join(d, "reason_verbal.jsonl")):
            for x in read_jsonl(os.path.join(d, "reason_verbal.jsonl")):
                if x["cond"] in keep and x["mention_id"] in qdom:
                    vb[(keep[x["cond"]], x["mention_id"])] = x["user"].split("[근거 — 중요한 순서]\n")[-1].split("\n\n")[0]
        rex = defaultdict(dict)
        for x in read_jsonl(os.path.join(d, "reason_extract.jsonl")):
            if x["mention_id"] not in qdom:                                          # Holdout 질의만 (개발 구간 문장은 k 고르기용)
                continue
            if "@" in x["cond"] and x["cond"] not in keep:
                continue
            cond = keep.get(x["cond"], x["cond"])
            dom = qdom.get(x["mention_id"], "")
            rex[x["mention_id"]][cond] = {"reason": x["reason"], "given": vb.get((cond, x["mention_id"])), "ops": [
                {"tag": o.get("tag"), "phrase": o.get("phrase"), "sentiment": o.get("sentiment"),
                 "cat": lk(dom, o.get("tag")).get("cat"), "dir": lk(dom, o.get("tag")).get("dir")}
                for st in x["ext"].get("stances") or [] for o in st.get("opinions") or [] if o.get("tag")]}
        gold_ops = {}
        for q in queries:
            qq = qobj.get(q["id"]) or {}
            gold_ops[q["id"]] = [{"tag": o.get("tag"), "phrase": o.get("phrase"), "sentiment": o.get("sentiment"), "cat": o.get("cat"), "dir": o.get("dir")}
                                 for o in qq.get("opinions") or []]
        reason = {"md": read_text("reason_t6.md"), "rows": read_csv("reason_t6_rows.csv"), "ext": rex, "gold_ops": gold_ops,
                  "params": read_json(os.path.join(d, "reason_params.json")) if os.path.exists(os.path.join(d, "reason_params.json")) else None,
                  "files": [finfo(os.path.join(d, f)) for f in ["reason_t6.md", "reason_t6_rows.csv", "reason_extract.jsonl", "reason_assign.json", "reason_params.json", "reason_verbal.jsonl", "labeling/5_이유평가_확인.xlsx", "labeling/6_온톨로지문장_확인.xlsx"]]}

    # ---------- 데이터 흐름 ----------
    ext_train = read_jsonl(os.path.join(d, "extract.jsonl"))
    n_st = lambda recs: sum(len((r.get("ext") or {}).get("stances") or []) for r in recs)
    hold = read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    flow = [
        {"stage": "원본 발화 (Train·Holdout 표본)", "file": finfo(os.path.join(ddir, "utterances.jsonl")),
         "code": "collect_youtube.py → build_corpus.py → (표본 고르기)", "count": f"{sum(1 for u in utts.values() if u['split'] == 'Train')} Train · {sum(1 for u in utts.values() if u['split'] == 'Holdout')} Holdout 구간",
         "fields": "utt_id, person, video_id, date, sponsored, text, split", "note": "자막 원문 — 로컬 전용. Holdout 은 2025~ 비협찬 영상"},
        {"stage": "가명 처리", "file": finfo(os.path.join(ddir, "persons.json")), "code": "persons.json 의 pseudonym",
         "count": ", ".join(f"{p} → {pseud[p]}" for p in sorted(pseud)), "fields": "pseudonym, intro",
         "note": "자막 본문의 이름 치환은 이 run 자료에서 확인 불가 (코드 추론: 수집 단계에서 별도 처리 없음)"},
        {"stage": "입장 추출 T1–T2 (Train)", "file": finfo(os.path.join(d, "extract.jsonl")), "code": "extract_stances.py (LLM tagger, asqp+v)",
         "count": f"{len(ext_train)}발화 → 입장 {n_st(ext_train)}개", "fields": "utt_id, ext.stances[topic, kind, domain, polarity, opinions…]", "note": ""},
        {"stage": "입장 추출 T1–T2 (Holdout = 정답)", "file": finfo(os.path.join(d, "extract_holdout.jsonl")), "code": "extract_stances.py --split Holdout",
         "count": f"{len(hold)}발화 → 입장 {n_st(hold)}개 → 질의 {len(qids)}개 (찬반이 있는 것)", "fields": "같은 형식", "note": "정답 = LLM 추출 (사람 확인 전)"},
        {"stage": "범주 배정 T3–T4 (코드북)", "file": finfo(os.path.join(d, "assign.json")), "code": "codebook.py → 사람 검토 → assign.py",
         "count": f"코드북 범주 {len(cname)}개 · 검토 {'완료' if book.get('reviewed') else '전'}", "fields": "map[도메인][꼬리표] → {cat, dir}", "note": "공통(G-) 범주 쓰지 않음"},
        {"stage": "입장 상자 T5 (관계도)", "file": finfo(os.path.join(d, "graph.json")), "code": "graph.py build()",
         "count": f"상자 {len(boxes)}개 · " + ", ".join(f"{p} {sum(b['holder'] == p for b in boxes)}" for p in persons_all), "fields": "id, holder, topic, kind, domain, polarity, opinions[cat, dir]", "note": "Train 만"},
        {"stage": "개발 구간 조정 (θ · RAG 설정)", "file": finfo(os.path.join(d, "params_t6.json")), "code": "extract_stances.py --split Dev → tune_t6.py · baselines_t6.py --split Dev",
         "count": (f"개발 구간 질의 {tuned.get('n_dev_queries')}개 → θ " + ", ".join(f"{k} {v:g}" for k, v in tuned.get("theta_by_cond", {}).items())) if tuned else "없음 (기본값)",
         "fields": "theta, theta_by_cond", "note": "Holdout 은 보지 않음"},
        {"stage": "조건별 입력 → 예측", "file": finfo(os.path.join(d, "predictions_t6.jsonl")), "code": "eval_t6.py (계산형) · baselines_t6.py (LLM)",
         "count": ", ".join(f"{c} {metrics[c]['n']}" for c in main_conds), "fields": "cond, mention_id, pred, confidence, U, c, borrowed, pi, trace / reason", "note": ""},
        {"stage": "이유 평가", "file": finfo(os.path.join(d, "reason_t6.md")), "code": "reason_t6.py (LLM 이유 문장 → 같은 추출기·배정 → 코드로 범주 F1)",
         "count": f"질의 {len(reason['rows'])}개 (정답 이유 범주가 있는 것)" if reason else "없음", "fields": "범주 집합 F1, 감성 일치", "note": "예측 LLM 은 범주 목록을 보지 않음"},
        {"stage": "평가", "file": finfo(os.path.join(d, "eval_t6.md")), "code": "metrics.summarize · macro_f1 · paired_bootstrap (2,000회, seed 0)",
         "count": f"질의 {len(qids)} · 처음 보는 대상 {len(unseen_ids)}", "fields": "macro-F1, 정확도, 95% 구간", "note": ""},
    ]

    # ---------- 진단 · 상태 ----------
    old_bl = read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl"))
    has_raw = Counter(x["cond"] for x in old_bl if "raw" in x)
    diag = {
        "files": [finfo(os.path.join(d, f)) for f in ["eval_t6.md", "eval_t6_rows.csv", "predictions_t6.jsonl", "predictions_t6_baselines.jsonl",
                                                      "baselines_t6.md", "sim_t6.csv", "hb_taste.csv", "graph.json", "extract_holdout.jsonl", "params_t6.json"]],
        "cache_stats": cache_stats, "raw_in_pred_file": dict(has_raw), "recompute": recompute,
        "metric_note": "macro_f1: 지지·조건부·거절 각각의 F1(=2TP/(2TP+FP+FN)) 평균. 단 정답과 예측 모두에 없는 범주는 평균에서 뺌 (metrics.py). "
                       "정확도 = 맞힌 수 ÷ 전체 (보류도 그 예측값으로 채점). 95% 구간 = 같은 질의끼리 짝지은 부트스트랩, 질의를 복원추출 2,000번, random.Random(0), 2.5·97.5 백분위",
    }

    data = mask({
        "meta": meta, "conds": {"main": main_conds, "llm": llm_conds, "calc": [c for c in CALC_CONDS_ORDER if c in preds], "extra": extra},
        "stances": STANCES, "queries": queries, "gold_dist": [sum(g == k for g in gold.values()) for k in STANCES],
        "preds": {c: {i: {k: v for k, v in preds[c][i].items() if k not in ("cond", "mention_id", "system")} for i in qids if i in preds[c]} for c in all_conds},
        "metrics": metrics, "by_person": by_person, "old": old, "calls": calls, "systems": systems,
        "utts": utts, "hold_ext": {k: v for k, v in hold_ext.items() if any(k in q["evidence"] for q in queries)}, "boxes": bx,
        "cname": cname, "trace": trace, "reason": reason, "sim": sim_rows, "hb": hb_rows, "dev": dev, "flow": flow, "diag": diag,
        "pseud": pseud,
    })
    js = json.dumps(data, ensure_ascii=False)
    leak = [v for v in real_vals if v in js]
    if leak:
        raise SystemExit("실명이 남아 있어 멈춤")
    open(os.path.join(out_dir, "data.json"), "w", encoding="utf-8").write(js)
    tpl = open(os.path.join(HERE, "explorer.html"), encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/", "window.DATA = " + js.replace("</", "<\\/") + ";")
    open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8").write(html)
    print(f"질의 {len(qids)} · 조건 {len(all_conds)} · LLM 캐시 {cache_stats} · 재계산 {recompute}")
    print(f"→ {os.path.join(out_dir, 'index.html')} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
