#!/usr/bin/env python3
"""T6 이유 평가 — 정답 입장의 이유(속성 범주·감성)와 각 조건이 낸 이유를 같은 규칙으로 비교한다.

.venv-st/bin/python experiments/fittwin/reason_t6.py --run mid_yt_theta --persons P01,P02

정답 이유 : Holdout(개발 구간) 발화 → extract_stances 추출기(LLM) → 의견 꼬리표 → assign.py 배정(LLM) → 코드북 범주 + 감성
LLM 기준선: 이미 낸 reason 문장 → **같은 추출기** → 의견 꼬리표 → **같은 배정** → 코드북 범주 + 감성
            예측하는 LLM 은 범주 목록을 보지 않는다 (끝난 답을 읽기만). 같은 꼬리표는 정답 쪽 배정을 그대로 씀
온톨로지  : O1·O2-HB 투표(infer_t6.Twin)를 다시 계산 → 범주를 투표 비중 π 순으로, 감성 = sign(m·β̂).
            몇 개를 낼지(상위 k 또는 π 문턱)는 개발 구간에서 고름 (Holdout 은 보지 않음)
온톨로지 문장: O1·O2-HB 의 결론(찬반)과 비중 큰 범주 k개(2 또는 3, 개발 구간에서)의 근거(좋게/아쉽게 볼 점 + 그 범주로 모인
            의견 꼬리표, 본인 말인지 남의 말인지)만 LLM 에 주고 이유 한 문장을 쓰게 함 (결론·근거를 바꾸거나 보태지 말 것).
            범주 이름·범주 목록은 주지 않음. 그 문장을 LLM 기준선과 **같은 추출기·같은 배정**에 넣어 채점 → 모든 조건이
            '줄글 → 추출 → 배정 → 비교' 같은 길. 충실도 = 문장에서 다시 뽑힌 범주가 넘겨준 범주와 얼마나 겹치나
단순 기준선 FREQ: 그 사람이 그 분야 Train 의견에서 자주 말한 범주 상위 k (k 는 개발 구간에서)
비교 (코드): 질의마다 범주 집합 F1 = 2|예측∩정답| / (|예측|+|정답|), 정밀도·재현율, 하나라도 맞음, 감성 일치(맞힌 범주끼리)
대상 질의 : 정답 의견 중 범주가 배정된 것이 하나 이상인 질의

출력 (run 폴더): reason_t6.md, reason_t6_rows.csv, reason_params.json, reason_extract.jsonl, reason_assign.json,
                 reason_verbal.jsonl (온톨로지 이유 문장과 넘겨준 근거),
                 labeling/5_이유평가_확인.xlsx (LLM 이유 문장 추출·배정을 사람이 확인하는 표본 40건),
                 labeling/6_온톨로지문장_확인.xlsx (O2-HB 문장이 근거에 충실한지 사람이 확인하는 표본 30건)
                 확인 엑셀은 이미 있으면 덮어쓰지 않음 (사람이 채운 표를 지키려고)
"""
import argparse, json, os, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, write_csv, get_llm, T6_PARAMS, STANCES  # noqa: E402
from graph import load_maps  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from assign import load_book, allowed, assign_llm  # noqa: E402
import extract_stances as X  # noqa: E402
from common import TagBook  # noqa: E402

LLM_CONDS = ["B0-인구", "B1-RAG", "B1-RAG+분포", "B2-원문", "G3-실명"]
ONTO = ["O1", "O2-HB"]
VERB_K = (2, 3)                                                                       # 온톨로지 문장에 담을 범주 수 후보 (개발 구간에서 고름)
SENT = {"긍정": 1, "부정": -1, "중립": 0}
sgn = lambda x: 0 if abs(x) < 1e-9 else (1 if x > 0 else -1)

VERB_SYSTEM = """너는 계산 모형이 낸 예측과 그 근거를 자연스러운 이유 한 문장으로 옮겨 쓴다.
주어진 결론과 근거만 쓴다. 결론을 바꾸거나, 근거에 없는 이유를 보태거나, 근거를 빼지 않는다. JSON으로만 답한다."""
VERB_USER = """[대상]
{topic} (종류: {kind} · 분야: {domain})

[모형의 결론] {stance}

[근거 — 중요한 순서]
{items}

이 인물이 이 대상에 대해 왜 '{stance}' 입장일지, 위 근거를 모두 담아 이유를 한 문장으로 쓴다.
JSON: {{"reason": "..."}}"""
FEEL = {1: "이 인물이 좋게 볼 점", -1: "이 인물이 아쉽게 볼 점", 0: "이 인물이 좋지도 나쁘지도 않게 볼 점"}


def gold_of(q):
    """질의의 정답 의견 → {범주: 감성 부호} (같은 범주 의견이 여럿이면 감성 평균의 부호)."""
    by = defaultdict(list)
    for o in q.get("opinions") or []:
        if o.get("cat"):
            by[o["cat"]].append(o.get("sentiment") or 0)
    return {c: sgn(np.mean(v)) for c, v in by.items()}


def score(pred, gold):
    """pred, gold: {범주: 감성}. → (F1, 정밀도, 재현율, 맞힘 여부, 맞힌 범주 감성 일치 [(같나)])."""
    P, G = set(pred), set(gold)
    inter = P & G
    f1 = 2 * len(inter) / (len(P) + len(G)) if (P or G) else 1.0
    prec = len(inter) / len(P) if P else None
    rec = len(inter) / len(G) if G else None
    return f1, prec, rec, bool(inter), [pred[c] == gold[c] for c in inter]


def summarize(rows):
    """rows: [(pred, gold)] → 지표 사전."""
    s = [score(p, g) for p, g in rows]
    sent = [x for r in s for x in r[4]]
    return {"n": len(rows), "f1": float(np.mean([r[0] for r in s])), "precision": float(np.mean([r[1] for r in s if r[1] is not None])) if any(r[1] is not None for r in s) else 0.0,
            "recall": float(np.mean([r[2] for r in s])), "hit": float(np.mean([r[3] for r in s])),
            "n_pred": float(np.mean([len(p) for p, _ in rows])), "empty": float(np.mean([len(p) == 0 for p, _ in rows])),
            "sent_agree": float(np.mean(sent)) if sent else None, "n_matched": len(sent)}


def boot_diff(a, b, n=2000, seed=0):
    """질의별 F1 두 줄의 평균 차이 (a − b) 와 95% 구간 (같은 질의끼리 복원추출)."""
    a, b = np.array(a), np.array(b)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(a), size=(n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--persons", default="P01,P02")
    ap.add_argument("--conds", default=",".join(LLM_CONDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hb-draws", type=int, default=1000)
    a = ap.parse_args()
    d = run_dir(a.run)
    persons = {p.strip() for p in a.persons.split(",") if p.strip()}
    conds = [c for c in a.conds.split(",") if c]
    book, _ = load_book(d)
    cname = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    classes, amap = load_maps(d)
    base_map = (amap or {}).get("map", {})
    llm = get_llm("tagger")
    ap_path = os.path.join(d, "reason_assign.json")
    extra = read_json(ap_path) if os.path.exists(ap_path) else {"gold": {}, "reason": {}}

    def known(dom, t):
        return t in base_map.get(dom, {}) or t in extra["gold"].get(dom, {}) or t in extra["reason"].get(dom, {})

    def lookup(dom, t):
        return base_map.get(dom, {}).get(t) or extra["gold"].get(dom, {}).get(t) or extra["reason"].get(dom, {}).get(t) or {"cat": None, "dir": 0}

    def assign_missing(pairs, where):
        """(도메인, 꼬리표, 예) 중 배정이 없는 것만 assign.py 와 같은 프롬프트로 배정."""
        by = defaultdict(list)
        for dom, t, ex in pairs:
            if not known(dom, t) and t not in {x[0] for x in by[dom]}:
                by[dom].append((t, ex))
        for dom, tags in by.items():
            got = assign_llm(llm, dom, allowed(book, dom), tags)
            extra[where].setdefault(dom, {}).update(got)
        json.dump(extra, open(ap_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return sum(len(v) for v in by.values())

    # ---------- 1. 정답 이유: 배정이 없는 꼬리표(개발 구간) 배정 ----------
    for fn in ["extract_dev.jsonl", "extract_holdout.jsonl"]:
        recs = [r for r in read_jsonl(os.path.join(d, fn)) if r["person"] in persons]
        pairs = [(s.get("domain", "기타"), o["tag"], f"{s['topic']}: {(o.get('phrase') or '')[:30]}")
                 for r in recs for s in r["ext"]["stances"] for o in (s.get("opinions") or []) if o.get("tag")]
        n = assign_missing(pairs, "gold")
        print(f"정답 꼬리표 배정 ({fn}): 새로 배정 {n}개")
    merged = {"map": {dom: {**base_map.get(dom, {}), **extra["gold"].get(dom, {})} for dom in set(base_map) | set(extra["gold"])}}
    Qd = {q["id"]: q for q in make_queries(d, persons, merged, classes, fname="extract_dev.jsonl", prefix="DQ")}
    Qh = {q["id"]: q for q in make_queries(d, persons, merged, classes, fname="extract_holdout.jsonl", prefix="HQ")}
    Gd = {i: gold_of(q) for i, q in Qd.items()}
    Gh = {i: gold_of(q) for i, q in Qh.items()}
    ids_d = [i for i in Qd if Gd[i]]
    ids_h = [i for i in Qh if Gh[i]]
    print(f"이유가 있는 질의: 개발 구간 {len(ids_d)}/{len(Qd)} · Holdout {len(ids_h)}/{len(Qh)}")

    # ---------- 2. LLM 기준선 이유 문장 → 같은 추출기 → 같은 배정 ----------
    preds = defaultdict(dict)
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        preds[x["cond"]][x["mention_id"]] = x
    tb = TagBook()
    if os.path.exists(os.path.join(d, "tags.json")):                                  # Holdout 추출과 같은 출발 꼬리표 목록
        tb.tags = {k: dict(v) for k, v in read_json(os.path.join(d, "tags.json")).items()}
    Qall = {**Qd, **Qh}
    ex_p = os.path.join(d, "reason_extract.jsonl")
    done = {(r["cond"], r["mention_id"]): r for r in read_jsonl(ex_p)} if os.path.exists(ex_p) else {}

    def ext(item):
        c, i, text = item
        q = Qall[i]
        u = {"text": text, "question": f"이 인물이 '{q['topic']}' ({q['kind']})에 대해 공개적으로 말한다면 어떤 입장일까? 이유는?"}
        e, meta = X.extract_one(llm, u, tb)
        return {"cond": c, "mention_id": i, "reason": u["text"], "question": u["question"], "ext": e, "model": meta.get("model")}

    def run_extract(items, label):
        """(조건, 질의, 이유 문장) → 같은 추출기. 이미 한 것은 건너뜀."""
        todo = [x for x in items if (x[0], x[1]) not in done or done[(x[0], x[1])]["reason"] != x[2]]   # 문장이 바뀌었으면 다시
        print(f"{label} 이유 문장 추출: 남은 {len(todo)}건", flush=True)
        with open(ex_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as pool:
            for k, r in enumerate(pool.map(ext, todo)):
                done[(r["cond"], r["mention_id"])] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                if (k + 1) % 200 == 0:
                    print(f"[{k + 1}/{len(todo)}]", flush=True)

    R = defaultdict(dict)                                                              # cond → qid → {범주: 감성}
    Rops = defaultdict(dict)

    def categorize():
        """추출된 꼬리표를 질의 분야의 범주로 배정 (없는 것만 LLM) → R, Rops 갱신."""
        pairs = []
        for (c, i), r in done.items():
            if i not in Qall:
                continue
            for s in r["ext"]["stances"]:
                for o in s.get("opinions") or []:
                    if o.get("tag"):
                        pairs.append((Qall[i]["domain"], o["tag"], f"{Qall[i]['topic']}: {(o.get('phrase') or '')[:30]}"))
        print(f"이유 꼬리표 배정: 새로 배정 {assign_missing(pairs, 'reason')}개", flush=True)
        for (c, i), r in done.items():
            if i not in Qall:
                continue
            dom = Qall[i]["domain"]
            by, ops = defaultdict(list), []
            for s in r["ext"]["stances"]:
                for o in s.get("opinions") or []:
                    if not o.get("tag"):
                        continue
                    m = lookup(dom, o["tag"])
                    ops.append({"tag": o["tag"], "phrase": o.get("phrase"), "sentiment": o.get("sentiment"), "cat": m.get("cat"), "dir": m.get("dir")})
                    if m.get("cat"):
                        by[m["cat"]].append(SENT.get(o.get("sentiment"), 0))
            R[c][i] = {k: sgn(np.mean(v)) for k, v in by.items()}
            Rops[c][i] = ops

    run_extract([(c, i, preds[c][i].get("reason") or "") for c in conds for i in ids_h if i in preds[c]], "LLM 기준선")

    # ---------- 3. 온톨로지 (O1·O2-HB) 재계산: 범주 순위와 감성, 범주마다 모인 의견 꼬리표 ----------
    from infer_t6 import Twin, TextSim
    graph = read_json(os.path.join(d, "graph.json"))
    boxes = graph["boxes"]
    tuned = read_json(os.path.join(d, "params_t6.json")) if os.path.exists(os.path.join(d, "params_t6.json")) else {}
    P = dict(T6_PARAMS, theta=tuned.get("theta", T6_PARAMS["theta"]))
    ts = TextSim([x for b in boxes + list(Qd.values()) + list(Qh.values()) for x in (b["topic"], b["kind"])])
    tw = Twin(boxes, P, ts, "cat", hb_opts={"draws": a.hb_draws, "tune": a.hb_draws, "chains": 2, "seed": 0})
    rank = {"O1": {}, "O2-HB": {}}
    evid = {"O1": {}, "O2-HB": {}}                                                     # 범주 → [(꼬리표, 본인 말인가)] (반영 무게 큰 상자부터)
    for Q in (Qd, Qh):
        for i, q in Q.items():
            for c in ONTO:
                pi, m, _, vl = tw.votes(q["holder"], q["topic"], q["kind"], q["domain"], c != "O1")
                lst = []
                for f, w in sorted(pi.items(), key=lambda t: -t[1]):
                    bh = tw.beta(q["holder"], f, q["domain"], "own" if c == "O1" else "hb")[0]
                    lst.append((f, w, sgn(m[f] * bh) if bh is not None else 0))
                rank[c][i] = lst
                top = {f for f, _, _ in lst[:max(VERB_K)]}
                ops, seen = defaultdict(list), set()
                for b, _, w in sorted(vl, key=lambda t: -t[2]):
                    if b["id"] in seen:
                        continue
                    seen.add(b["id"])
                    for o in b.get("opinions") or []:
                        if o.get("cat") in top and o.get("tag") and o["tag"] not in [t for t, _ in ops[o["cat"]]]:
                            ops[o["cat"]].append((o["tag"], b["holder"] == q["holder"]))
                evid[c][i] = {f: ops[f][:2] for f in top}
    freq = defaultdict(Counter)                                                        # 단순 기준선: 사람 × 분야 Train 의견 범주 빈도
    for b in boxes:
        for o in b.get("opinions") or []:
            if o.get("cat"):
                freq[(b["holder"], b["domain"])][o["cat"]] += 1
    fsent = defaultdict(list)
    for b in boxes:
        for o in b.get("opinions") or []:
            if o.get("cat"):
                fsent[(b["holder"], b["domain"], o["cat"])].append(o.get("sentiment") or 0)

    def onto(c, i, rule):
        lst = rank[c][i]
        if not lst:
            return {}
        kind, v = rule
        keep = lst[:v] if kind == "top" else [x for x in lst if x[1] >= v] or lst[:1]
        return {f: s for f, _, s in keep}

    def freqpred(Q, i, k):
        q = Q[i]
        return {f: sgn(np.mean(fsent[(q["holder"], q["domain"], f)])) for f, _ in freq[(q["holder"], q["domain"])].most_common(k)}

    # ---------- 3b. 온톨로지 문장: 결론 + 상위 k 범주의 근거 → LLM 이 한 문장으로 (범주 이름은 주지 않음) ----------
    stance_of = defaultdict(dict)                                                      # 결론은 eval_t6 / tune_t6 의 예측 그대로
    for fn in ["predictions_t6.jsonl", "predictions_t6_dev.jsonl"]:
        for x in read_jsonl(os.path.join(d, fn)):
            if x["cond"] in ONTO:
                stance_of[x["cond"]][x["mention_id"]] = x["pred"]
    vb_p = os.path.join(d, "reason_verbal.jsonl")
    vdone = {(r["cond"], r["mention_id"]): r for r in read_jsonl(vb_p)} if os.path.exists(vb_p) else {}

    def items_text(c, i, k):
        out = []
        for n, (f, _, s) in enumerate(rank[c][i][:k], 1):
            said = ", ".join(f"'{t}' ({'본인이 예전에 한 말' if own else '비슷한 사람의 말'})" for t, own in evid[c][i].get(f, []))
            out.append(f"{n}. {FEEL[s]} — 근거가 된 말: {said}")
        return "\n".join(out)

    def vuser(c, i, k):
        q = Qall[i]
        return VERB_USER.format(topic=q["topic"], kind=q["kind"], domain=q["domain"], stance=stance_of[c][i], items=items_text(c, i, k))

    def verb(item):
        c, i, k = item
        user = vuser(c, i, k)
        text, meta = llm.chat(system=VERB_SYSTEM, user=user, temperature=0, max_tokens=200, seed=0, json_mode=True)
        from ftcommon import parse_json
        j = parse_json(text) or {}
        return {"cond": f"{c}-문장@{k}", "mention_id": i, "k": k, "stance": stance_of[c][i], "given": {f: s for f, _, s in rank[c][i][:k]},
                "user": user, "reason": j.get("reason", "") if isinstance(j, dict) else "", "raw": text, "model": meta.get("model")}

    def run_verbal(items, label):
        todo = [x for x in items if rank[x[0]][x[1]] and ((f"{x[0]}-문장@{x[2]}", x[1]) not in vdone
                                                          or vdone[(f"{x[0]}-문장@{x[2]}", x[1])]["user"] != vuser(*x))]   # 근거가 바뀌었으면 다시
        for x in items:                                                                # 근거가 없어진 질의는 예전 문장을 지움
            if not rank[x[0]][x[1]]:
                vdone.pop((f"{x[0]}-문장@{x[2]}", x[1]), None)
                done.pop((f"{x[0]}-문장@{x[2]}", x[1]), None)
        print(f"{label} 온톨로지 문장 만들기: 남은 {len(todo)}건", flush=True)
        with open(vb_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as pool:
            for k, r in enumerate(pool.map(verb, todo)):
                vdone[(r["cond"], r["mention_id"])] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                if (k + 1) % 200 == 0:
                    print(f"[{k + 1}/{len(todo)}]", flush=True)
        run_extract([(r["cond"], r["mention_id"], r["reason"]) for r in vdone.values()], f"{label} 온톨로지")

    run_verbal([(c, i, k) for c in ONTO for k in VERB_K for i in ids_d], "개발 구간")
    categorize()

    # ---------- 4. 개발 구간에서 개수 규칙 고르기 ----------
    rules = [("top", k) for k in (1, 2, 3, 4)] + [("pi", t) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)]
    rname = lambda r: f"상위 {r[1]}개" if r[0] == "top" else f"π ≥ {r[1]:g}"
    dev_tab, chosen = [], {}
    for c in ONTO:                                                                     # 문장: 범주 k개를 담은 줄글 → 추출·배정 후 F1
        best = None
        for k in VERB_K:
            s = summarize([(R[f"{c}-문장@{k}"].get(i, {}), Gd[i]) for i in ids_d])
            dev_tab.append((f"{c}-문장", f"상위 {k}개", s))
            if best is None or s["f1"] > best[1] + 1e-9:
                best = (("top", k), s["f1"])
        chosen[f"{c}-문장"] = best[0]
    for c in ONTO:
        best = None
        for r in rules:
            s = summarize([(onto(c, i, r), Gd[i]) for i in ids_d])
            dev_tab.append((c, rname(r), s))
            if best is None or s["f1"] > best[1] + 1e-9:
                best = (r, s["f1"])
        chosen[c] = best[0]
    bestk = None
    for k in (1, 2, 3, 4):
        s = summarize([(freqpred(Qd, i, k), Gd[i]) for i in ids_d])
        dev_tab.append(("FREQ", f"상위 {k}개", s))
        if bestk is None or s["f1"] > bestk[1] + 1e-9:
            bestk = (k, s["f1"])
    chosen["FREQ"] = ("top", bestk[0])
    json.dump({c: {"rule": r[0], "value": r[1], "name": rname(r)} for c, r in chosen.items()} | {"source": "개발 구간 이유 F1 최대 (reason_t6.py)"},
              open(os.path.join(d, "reason_params.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---------- 5. Holdout: 고른 k 로 온톨로지 문장 → 채점 ----------
    run_verbal([(c, i, chosen[f"{c}-문장"][1]) for c in ONTO for i in Qh], "Holdout")
    categorize()
    PR = {"FREQ": {i: freqpred(Qh, i, chosen["FREQ"][1]) for i in ids_h}}
    for c in ONTO:
        PR[c] = {i: onto(c, i, chosen[c]) for i in ids_h}
        PR[f"{c}-문장"] = {i: R[f"{c}-문장@{chosen[c + '-문장'][1]}"].get(i, {}) for i in ids_h}
    for c in conds:
        PR[c] = {i: R[c].get(i, {}) for i in ids_h}
    order = ["FREQ", "O1", "O2-HB", "O1-문장", "O2-HB-문장"] + conds
    REF = "O2-HB-문장"                                                                 # 비교 기준: 줄글로 같은 길을 지난 O2-HB
    res = {c: summarize([(PR[c][i], Gh[i]) for i in ids_h]) for c in order}
    faith = {}                                                                         # 충실도: 넘겨준 범주 vs 문장에서 다시 뽑힌 범주
    for c in ONTO:
        key = f"{c}-문장@{chosen[c + '-문장'][1]}"
        refl, outs, sa, empty = [], [], [], 0
        for i in ids_h:
            v = vdone.get((key, i))
            if not v:
                continue
            given, got = v["given"], R[key].get(i, {})
            refl.append(len(set(given) & set(got)) / len(given))
            if got:
                outs.append(len(set(got) - set(given)) / len(got))
            else:
                empty += 1
            sa += [given[f] == got[f] for f in set(given) & set(got)]
        faith[c] = {"n": len(refl), "reflect": float(np.mean(refl)), "outside": float(np.mean(outs)), "sent": float(np.mean(sa)) if sa else None, "empty": empty}
    f1q = {c: [score(PR[c][i], Gh[i])[0] for i in ids_h] for c in order}
    byp = {p: {c: summarize([(PR[c][i], Gh[i]) for i in ids_h if Qh[i]["holder"] == p]) for c in order} for p in sorted(persons)}
    o2p = {x["mention_id"]: x["pred"] for x in read_jsonl(os.path.join(d, "predictions_t6.jsonl")) if x["cond"] == "O2-HB"}

    L = ["# T6 이유 평가 — 정답 이유(속성 범주·감성) vs 각 조건이 낸 이유", "",
         f"- 대상: 정답 의견에 범주가 하나 이상 있는 질의 — Holdout {len(ids_h)}/{len(Qh)} · 개발 구간 {len(ids_d)}/{len(Qd)}",
         f"- 정답 이유: 질의당 범주 평균 {np.mean([len(Gh[i]) for i in ids_h]):.2f}개 (LLM 추출 → assign 배정, 사람 확인 전)",
         "- LLM 기준선: 이미 낸 reason 문장을 정답과 같은 추출기·배정으로 범주화 (예측 LLM 은 범주 목록을 보지 않음)",
         "- 온톨로지 범주 그대로: 투표 비중 π 순 범주, 개수 규칙은 개발 구간에서 고름 → " + ", ".join(f"{c} {rname(chosen[c])}" for c in ["FREQ"] + ONTO),
         "- 온톨로지 문장: 결론 + 비중 큰 범주 k개의 근거(좋게/아쉽게 볼 점, 모인 의견 꼬리표)만 LLM 에 주고 한 문장 → LLM 기준선과 같은 추출기·배정 → "
         + ", ".join(f"{c} {rname(chosen[c + '-문장'])}" for c in ONTO) + " (개발 구간에서 2·3 중 고름)",
         "- F1 = 질의마다 2|예측∩정답|/(|예측|+|정답|) 의 평균. 감성 일치 = 맞힌 범주끼리 긍정/중립/부정이 같은 비율", "",
         "| 조건 | 이유 F1 | 정밀도 | 재현율 | 하나라도 맞음 | 낸 범주 수 | 범주 0개 | 감성 일치 (맞힌 범주 수) | O2-HB 문장 − 이 조건 (F1, 95% 구간) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in order:
        s = res[c]
        bt = "" if c == REF else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot_diff(f1q[REF], f1q[c]))
        name = {"FREQ": f"FREQ (자주 말한 범주 {rname(chosen['FREQ'])})", "O1": f"O1 범주 그대로 ({rname(chosen['O1'])})",
                "O2-HB": f"O2-HB 범주 그대로 ({rname(chosen['O2-HB'])})", "O1-문장": f"O1 문장 ({rname(chosen['O1-문장'])})",
                "O2-HB-문장": f"O2-HB 문장 ({rname(chosen['O2-HB-문장'])})"}.get(c, c)
        L.append(f"| {name} | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['hit']:.3f} | {s['n_pred']:.2f} | {s['empty']:.2f} | "
                 f"{s['sent_agree']:.3f} ({s['n_matched']}) | {bt} |" if s["sent_agree"] is not None else f"| {name} | {s['f1']:.3f} | – | – | – | – | – | – | {bt} |")
    L += ["", "## 온톨로지 문장의 충실도 (넘겨준 범주 vs 문장에서 다시 뽑힌 범주, Holdout)", "",
          "| 조건 | 문장 수 | 넘겨준 범주가 다시 뽑힌 비율 | 다시 뽑힌 범주 중 넘겨주지 않은 것 | 겹친 범주의 감성 일치 | 범주 0개 문장 |", "|---|---|---|---|---|---|"]
    for c in ONTO:
        x = faith[c]
        L.append(f"| {c} 문장 | {x['n']} | {x['reflect']:.3f} | {x['outside']:.3f} | {x['sent']:.3f} | {x['empty']} |")
    L += ["", "## 사람별 이유 F1", "", "| 조건 | " + " | ".join(byp) + " |", "|---|" + "---|" * len(byp)]
    for c in order:
        L.append(f"| {c} | " + " | ".join(f"{byp[p][c]['f1']:.3f} (n {byp[p][c]['n']})" for p in byp) + " |")
    ok_ids = [i for i in ids_h if o2p.get(i) == Qh[i]["gold"]]
    bad_ids = [i for i in ids_h if o2p.get(i) != Qh[i]["gold"]]
    L += ["", "## 찬반이 맞았을 때 / 틀렸을 때 이유 F1 (O2-HB 찬반 기준으로 나눔)", "", "| 조건 | O2-HB 찬반 맞음 | O2-HB 찬반 틀림 |", "|---|---|---|"]
    for c in order:
        L.append(f"| {c} | {np.mean([score(PR[c][i], Gh[i])[0] for i in ok_ids]):.3f} (n {len(ok_ids)}) | {np.mean([score(PR[c][i], Gh[i])[0] for i in bad_ids]):.3f} (n {len(bad_ids)}) |")
    L += ["", "## 자주 낸 범주 (상위 6)", ""]
    L.append("- 정답: " + ", ".join(f"{cname.get(k, k)} {v}" for k, v in Counter(c for i in ids_h for c in Gh[i]).most_common(6)))
    for c in order:
        L.append(f"- {c}: " + ", ".join(f"{cname.get(k, k)} {v}" for k, v in Counter(f for i in ids_h for f in PR[c][i]).most_common(6)))
    L += ["", "## 개발 구간 — 개수 규칙별 이유 F1 (고르기용)", "", "| 조건 | 규칙 | 이유 F1 | 정밀도 | 재현율 | 낸 범주 수 |", "|---|---|---|---|---|---|"]
    for c, rn, s in dev_tab:
        mark = " ← 고름" if rn == rname(chosen[c]) else ""
        L.append(f"| {c} | {rn}{mark} | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['n_pred']:.2f} |")
    L += ["", "한계: 정답 이유와 LLM·온톨로지 문장의 범주화 모두 LLM(추출·배정)이라 사람 확인 전. labeling/5_이유평가_확인.xlsx (LLM 이유 쪽), "
          "labeling/6_온톨로지문장_확인.xlsx (온톨로지 문장이 근거에 충실한지) 로 표본을 확인할 것."]
    open(os.path.join(d, "reason_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    fmt = lambda m: " | ".join(f"{cname.get(k, k)}{({1: '+', -1: '−', 0: '0'})[v]}" for k, v in m.items())
    write_csv(os.path.join(d, "reason_t6_rows.csv"),
              ["질의 ID", "사람", "대상", "종류", "도메인", "정답 찬반", "정답 이유 범주(감성)"] + [f"{c} 이유" for c in order] + [f"{c} F1" for c in order],
              [[i, Qh[i]["holder"], Qh[i]["topic"], Qh[i]["kind"], Qh[i]["domain"], Qh[i]["gold"], fmt(Gh[i])]
               + [fmt(PR[c][i]) for c in order] + [round(score(PR[c][i], Gh[i])[0], 3) for c in order] for i in ids_h])

    # ---------- 6. 사람 확인 표본 (LLM 이유 쪽 추출·배정) ----------
    real_p = os.path.join(HERE, "..", "..", "data", "influencers", "real_names.json")
    real = [v for v in (read_json(real_p).values() if os.path.exists(real_p) else []) if isinstance(v, str) and v.strip()]

    def mask(s):                                                                       # 표본 표에 실명이 남지 않게
        s = str(s or "")
        for v in real:
            s = s.replace(v, "[실명 가림]")
        return s
    from openpyxl import Workbook
    os.makedirs(os.path.join(d, "labeling"), exist_ok=True)
    x5 = os.path.join(d, "labeling", "5_이유평가_확인.xlsx")
    if os.path.exists(x5):                                                             # 사람이 채우는 중일 수 있으니 덮어쓰지 않음
        print(f"이미 있음, 그대로 둠: {x5}")
    else:
        rng = random.Random(0)
        sample = rng.sample([(c, i) for c in conds for i in ids_h if (c, i) in done], 40)
        wb = Workbook()
        ws = wb.active
        ws.title = "확인"
        ws.append(["번호", "조건", "질의 ID", "대상 (종류)", "LLM 이유 문장", "뽑힌 의견 꼬리표 (감성)", "배정된 범주 (방향)", "정답 이유 범주(감성)",
                   "꼬리표가 문장 내용과 맞나 (예/아니오)", "범주 배정이 맞나 (예/아니오)", "메모"])
        for n, (c, i) in enumerate(sample, 1):
            ops = Rops[c][i]
            ws.append([n, c, i, f"{Qh[i]['topic']} ({Qh[i]['kind']})", mask(done[(c, i)]["reason"]),
                       " | ".join(f"{o['tag']} ({o['sentiment']})" for o in ops),
                       " | ".join(f"{cname.get(o['cat'], '없음')}{({1: '+', -1: '−'}).get(o['dir'], '')}" for o in ops), fmt(Gh[i]), "", "", ""])
        for col, w in zip("ABCDEFGHIJK", [5, 12, 10, 22, 60, 40, 30, 30, 14, 14, 20]):
            ws.column_dimensions[col].width = w
        wb.save(x5)
    x6 = os.path.join(d, "labeling", "6_온톨로지문장_확인.xlsx")
    if os.path.exists(x6):
        print(f"이미 있음, 그대로 둠: {x6}")
    else:                                                                              # O2-HB 문장이 넘겨준 근거만 담았는지 사람이 확인
        key = f"O2-HB-문장@{chosen['O2-HB-문장'][1]}"
        sample = random.Random(0).sample([i for i in ids_h if (key, i) in vdone], 30)
        wb = Workbook()
        ws = wb.active
        ws.title = "확인"
        ws.append(["번호", "질의 ID", "대상 (종류)", "모형의 결론", "LLM 에 넘겨준 근거", "만들어진 이유 문장", "넘겨준 범주 (감성)", "문장에서 다시 뽑힌 범주 (감성)",
                   "결론과 맞나 (예/아니오)", "근거를 빠짐없이 담았나 (예/아니오)", "근거에 없는 말을 보탰나 (예/아니오)", "메모"])
        for n, i in enumerate(sample, 1):
            v = vdone[(key, i)]
            ws.append([n, i, f"{Qh[i]['topic']} ({Qh[i]['kind']})", v["stance"], mask(v["user"].split("[근거 — 중요한 순서]\n")[1].split("\n\n")[0]),
                       mask(v["reason"]), fmt(v["given"]), fmt(R[key].get(i, {})), "", "", "", ""])
        for col, w in zip("ABCDEFGHIJKL", [5, 10, 22, 8, 60, 60, 26, 26, 12, 14, 14, 20]):
            ws.column_dimensions[col].width = w
        wb.save(x6)
    print("\n".join(L[:20]))
    print(f"→ {os.path.join(d, 'reason_t6.md')}")


if __name__ == "__main__":
    main()
