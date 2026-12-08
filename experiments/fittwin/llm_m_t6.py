#!/usr/bin/env python3
"""T6 LLM-m + δ (12/08 cc62) — 대상의 위치 m 을 LLM 에게(사람 정보 없이) 묻고, 사람별 기준점 차이 δ 를 HB 로 더한다.

CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/llm_m_t6.py --run cc62                  # Dev (먼저)
CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/llm_m_t6.py --run cc62 --split holdout  # Holdout
  답 없는 질문은 <폴더>/pending 에 쌓인다 → claude_relay.py pack/unpack 으로 답을 채우고 같은 명령을 다시 실행.
  이미 물은 (대상, 종류, 분야, 속성) 은 llm_m_cache.json 에 남겨 다시 묻지 않는다.

왜
  O3 의 m 은 닮은 사람들이 '다른 물건'에 대해 말한 방향까지 섞어 평균한다 (예: C28 · 파이브 가이즈 가격대 m = −0.26,
  아몬드·빙과의 '착한 가격'에서 옴). 상한 실험에서 m 이 가장 큰 병목이었다.
  그래서 역할을 나눈다: 대상 지식(어디쯤인가)은 LLM, 개인차(취향 β̂, 기준점 δ)는 온톨로지.

방법
  1. m_LLM(대상, 속성): 대상 이름·종류·분야와 코드북 속성(+/− 라벨)만 주고, '같은 종류 안에서' 어느 쪽인지 −1…+1 로 묻는다.
     뜻: 이 대상의 그 속성을 말하는 사람 중 + 쪽이라 말할 비율이 p 면 2p−1 (사람 발화로 만든 m 과 같은 척도). 모르면 null.
     물을 것: Train 의견이 달린 (대상, 속성) 전부 + Dev 질의마다 O3 π 상위 속성(최대 8개, π ≥ 0.02).
  2. δ̂: Train 의견마다 차이 = 방향 d(±1) − m_LLM. hb_taste.fit_taste 에 사람 × 속성별 차이 목록을 넣어 HB 로 추정
     (β̂ 와 같은 모형: δ[p,f] = μ_f + σ_f·z, 당기는 정도 κ_f 를 데이터가 정함). 의견이 없는 사람·속성은 μ_f.
  3. 예측 (Dev 첫 표는 θ = O3 가 Dev 에서 고른 값 고정). U = Σ π·m·β̂, π·β̂ 는 O3 그대로, m 만 바꾼다.
       O3            : m = 지금 m (닮은 사람 의견 평균)
       O3+δ          : m = clip(지금 m + δ̂)
       O3+LLMm       : m = m_LLM (null 이거나 묻지 않은 속성은 지금 m)
       O3+LLMm+δ     : m = clip(m_LLM + δ̂)
       O3+LLMm+δ개인 : m = clip(m_LLM + δ̂ − μ_f)  — μ_f(속성 평균 치우침, 대부분 언급 편향)를 빼고 개인 차이만
  Dev: θ 를 Dev 절반에서 고르고 나머지 절반에서 채점하는 비교도 함께 (무작위 반 나누기 20번 × 2).
  Holdout: θ 는 조건마다 Dev 전체에서 고른 값으로 고정. 정답·상식 판정·④ 는 cs_split_t6.py 와 같은 파일.
  한계: m_LLM 은 Claude 가 매긴 값으로 사람이 검수하지 않았다. Dev 에서 θ 를 같은 Dev 로 훑은 표는 낙관적 참고값.
        대상 이름에 평가어가 남아 있으면('비싼 …') m_LLM 이 그 말을 따를 수 있다.

출력 (run 폴더): llm_m_t6.md · llm_m_t6.csv · llm_m_t6_holdout.md · llm_m_values(_holdout).json · llm_m_U(_holdout).json
                 llm_m_delta.json (δ̂, μ_f, σ_f, κ_f) · llm_m_cache.json (물은 값, null 포함)
                 llm_m_terms(_holdout).json (질의별 [속성, π, m, β̂] — O3 · O3+LLMm+δ개인)
"""
import argparse, csv, json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, get_llm, parse_json, T6_PARAMS, STANCES  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402

CHUNK = 25          # 질문 하나에 넣는 대상 수
TOPK, PIMIN = 8, 0.02

SYSTEM = """너는 상품·대상에 대한 일반 지식으로 속성의 위치를 매기는 평가자다. 특정 인물 정보는 없고, 쓰지도 않는다.
대상마다 주어진 속성 각각에 대해, 같은 종류(같은 '종류' 칸) 안에서 이 대상이 + 쪽과 − 쪽 중 어디쯤인지 −1 … +1 사이 숫자로 답한다.
숫자의 뜻: 이 대상의 그 속성을 말하는 보통 사람들 중 + 쪽 라벨로 말할 사람 비율이 p 라면 2p − 1.
  +1 = 거의 모두 + 쪽이라 말함, 0 = 반반이거나 보통, −1 = 거의 모두 − 쪽이라 말함. 0.1 단위로 답한다.
대상을 모르면 이름·종류·분야에서 일반적으로 짐작할 수 있는 만큼 답하고, 짐작할 근거가 전혀 없으면 null.
출력은 JSON 하나: {"대상 번호": {"속성 ID": 숫자 또는 null, ...}, ...}. 설명은 쓰지 않는다."""


def user_text(dom, items, info):
    """items: [(번호, 대상, 종류, [속성 ID…])]"""
    used = sorted({f for *_, fs in items for f in fs})
    L = [f"[분야] {dom}", "", "[속성] ID · 이름 · + 쪽 / − 쪽"]
    for f in used:
        c = info[f]
        L.append(f"{f} · {c['name']} · + {c.get('plus', '')} / − {c.get('minus', '')}")
    L += ["", "[대상] 번호 · 대상 · 종류 · 물을 속성"]
    for k, t, kind, fs in items:
        L.append(f"{k} · {t} · {kind} · {', '.join(fs)}")
    return "\n".join(L)


def cut(U, th):
    return "지지" if U >= th else "거절" if U <= -th else "조건부"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="dev", choices=["dev", "holdout"],
                    help="holdout: θ 는 Dev 결과(llm_m_U.json)에서 조건마다 고른 값으로 고정하고 Holdout 을 채점")
    a = ap.parse_args()
    HO = a.split == "holdout"
    sfx = "_holdout" if HO else ""
    d = run_dir(a.run)
    P = dict(T6_PARAMS)
    prm = read_json(os.path.join(d, "params_t6.json"))
    th = (prm.get("theta_by_cond") or {}).get("O3", prm.get("theta", P["theta"]))
    P["theta"] = th
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    info = {}
    for dom, v in cb["domains"].items():
        for c in (v["categories"] if isinstance(v, dict) else v):
            info[c["id"]] = c

    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    if HO:
        dev = read_json(os.path.join(d, "llm_m_U.json"))                           # Dev 의 U (split=dev 를 먼저 돌려야 함)
        qs = make_queries(d, {b["holder"] for b in boxes}, amap, classes)
    else:
        qs = make_queries(d, {b["holder"] for b in boxes}, amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    gold = {q["id"]: q["gold"] for q in qs}
    ts = TextSim([x for b in boxes + qs for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts=hbo)

    # ---- 1. 물을 (대상, 속성) ----
    need = defaultdict(set)                                                         # (대상, 종류, 분야) → 속성
    for b, f, dd, _ in tw.items:
        if f in info:
            need[(b["topic"], b["kind"], b["domain"])].add(f)
    votes = {}
    for q in qs:
        pi, m, bor, _ = tw.votes(q["holder"], q["topic"], q["kind"], q["domain"], True)
        votes[q["id"]] = (pi, m)
        top = [f for f, w in sorted(pi.items(), key=lambda t: -t[1]) if w >= PIMIN and f in info][:TOPK]
        need[(q["topic"], q["kind"], q["domain"])] |= set(top)
    cov = [sum(w for f, w in sorted(votes[q["id"]][0].items(), key=lambda t: -t[1])[:TOPK] if w >= PIMIN) for q in qs if votes[q["id"]][0]]
    print(f"{'Holdout' if HO else 'Dev'} 질의 {len(qs)} · 물을 대상 {len(need)} · (대상,속성) {sum(len(v) for v in need.values())} · "
          f"Dev π 덮는 비율 평균 {sum(cov) / max(1, len(cov)):.2f} · θ {th}", flush=True)

    cpath = os.path.join(d, "llm_m_cache.json")                                    # 이미 물은 (대상, 종류, 분야, 속성) → 값 또는 null
    cache = {}
    if os.path.exists(cpath):
        cache = {(x["topic"], x["kind"], x["domain"], x["cat"]): x["m_llm"] for x in read_json(cpath)}
    bydom = defaultdict(list)
    for (t, kind, dom), fs in sorted(need.items()):
        fs = {f for f in fs if (t, kind, dom, f) not in cache}                     # 안 물은 것만
        if fs:
            bydom[dom].append((t, kind, sorted(fs)))
    jobs = []
    for dom, lst in sorted(bydom.items()):
        for i in range(0, len(lst), CHUNK):
            items = [(f"T{j + 1:02d}", t, kind, fs) for j, (t, kind, fs) in enumerate(lst[i:i + CHUNK])]
            jobs.append((dom, items))
    llm = get_llm("judge")

    def ask(job):
        dom, items = job
        txt, _ = llm.chat(SYSTEM, user_text(dom, items, info), temperature=0.0, seed=0, json_mode=True)
        return dom, items, txt
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ask, jobs))
    got, bad, empty = 0, 0, 0
    for dom, items, txt in res:
        j = parse_json(txt) or {}
        for k, t, kind, fs in items:
            row = j.get(k)
            if not isinstance(row, dict):                                          # 답이 없음 (릴레이 대기) → 캐시에 안 넣고 다음에 다시 물음
                empty += len(fs)
                continue
            for f in fs:
                v = row.get(f)
                ok = isinstance(v, (int, float)) and -1.0 <= v <= 1.0
                cache[(t, kind, dom, f)] = float(v) if ok else None
                got += ok
                bad += (v is not None and not ok)
    nask = sum(len(fs) for _, items in jobs for *_, fs in items)
    print(f"새 질문 {len(jobs)}개 · 새 (대상,속성) {nask} · 값 {got} · 형식 오류 {bad} · 답 없음 {empty}", flush=True)
    json.dump([{"topic": t, "kind": k, "domain": dm, "cat": f, "m_llm": v} for (t, k, dm, f), v in sorted(cache.items())],
              open(cpath, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    if empty:
        raise SystemExit("답 없는 질문이 있습니다. 릴레이 답을 채운 뒤 다시 실행하세요.")
    mllm = {(t, k, dm, f): v for (t, k, dm, f), v in cache.items() if v is not None and f in need.get((t, k, dm), ())}
    nask = sum(len(v) for v in need.values())
    json.dump([{"topic": t, "kind": k, "domain": dm, "cat": f, "m_llm": v} for (t, k, dm, f), v in sorted(mllm.items())],
              open(os.path.join(d, f"llm_m_values{sfx}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)

    # ---- 2. δ̂ (HB) ----
    from hb_taste import fit_taste
    diffs = defaultdict(lambda: defaultdict(list))
    for b, f, dd, _ in tw.items:
        v = mllm.get((b["topic"], b["kind"], b["domain"], f))
        if v is not None:
            diffs[b["holder"]][f].append(dd - v)
    ev = {p: {f: list(x) for f, x in fs.items()} for p, fs in diffs.items()}
    r = fit_taste(ev, **hbo)

    def delta(p, f):
        if (p, f) in r["beta"] and r["n"].get((p, f)):
            return r["beta"][(p, f)]
        return r["mu"].get(f, 0.0)
    json.dump({"mu": r["mu"], "sigma": r["sigma"], "kappa": r["kappa"], "sig_e": r["sig_e"],
               "rhat_max": r.get("rhat_max"), "divergences": r.get("divergences"),
               "delta": [{"person": p, "cat": f, "delta": round(v, 4), "n": r["n"].get((p, f), 0)}
                         for (p, f), v in sorted(r["beta"].items()) if r["n"].get((p, f))]},
              open(os.path.join(d, "llm_m_delta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)

    # ---- 3. Dev 예측 ----
    CONDS = ["O3", "O3+δ", "O3+LLMm", "O3+LLMm+δ", "O3+LLMm+δ개인"]
    clip = lambda x: max(-1.0, min(1.0, x))                                         # noqa: E731
    Us = {c: {} for c in CONDS}
    TERMS = ("O3", "O3+LLMm+δ개인")                                                 # 속성별 기여를 남길 조건 (부정 가중 실험 neg_weight_t6.py 용)
    Ts = {c: {} for c in TERMS}
    used_llm = Counter()
    for q in qs:
        pi, m = votes[q["id"]]
        p, dom = q["holder"], q["domain"]
        U = {c: 0.0 for c in CONDS}
        for f, w in pi.items():
            bh, n, prior, kap = tw.beta(p, f, dom, "cv")
            if bh is None:
                continue
            ml = mllm.get((q["topic"], q["kind"], dom, f))
            dl = delta(p, f)
            dp = dl - r["mu"].get(f, 0.0)                                           # 개인 부분만 (속성 평균 치우침 μ_f 뺌)
            used_llm[ml is not None] += 1
            mm = {"O3": m[f], "O3+δ": clip(m[f] + dl),
                  "O3+LLMm": ml if ml is not None else m[f],
                  "O3+LLMm+δ": clip((ml if ml is not None else m[f]) + dl),
                  "O3+LLMm+δ개인": clip((ml if ml is not None else m[f]) + dp)}
            for c in CONDS:
                U[c] += w * mm[c] * bh
            for c in TERMS:
                Ts[c].setdefault(q["id"], []).append([f, round(w, 5), round(mm[c], 4), round(bh, 4)])
        for c in CONDS:
            Us[c][q["id"]] = U[c]
    json.dump({"gold": gold, "U": Us}, open(os.path.join(d, f"llm_m_U{sfx}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"gold": gold, "terms": Ts, "person": {q["id"]: q["holder"] for q in qs}},                  # 질의 → [속성, π, m, β̂]
              open(os.path.join(d, f"llm_m_terms{sfx}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    if HO:
        return holdout_report(d, gold, Us, CONDS, dev, len(mllm), nask, used_llm)
    rows = {c: [{"mention_id": i, "pred": cut(u, th), "confidence": "답"} for i, u in Us[c].items()] for c in CONDS}

    def rej(rs):
        tp = sum(x["pred"] == "거절" and gold[x["mention_id"]] == "거절" for x in rs)
        pp = sum(x["pred"] == "거절" for x in rs)
        gp = sum(gold[x["mention_id"]] == "거절" for x in rs)
        return tp / gp if gp else 0.0, pp

    gd = Counter(gold.values())
    L = ["# T6 LLM-m + δ — Dev (cc62)", "",
         f"Dev 질의 {len(qs)} · 정답 지지/조건부/거절 {gd['지지']}/{gd['조건부']}/{gd['거절']} · θ {th} (O3 가 Dev 에서 고른 값, 다시 고르지 않음)",
         f"m_LLM: 대상 {len(need)} · 값 {len(mllm)}/{nask} · Claude 서브에이전트, 사람 검수 없음 · 질의 계산에서 m_LLM 을 쓴 속성 비율 "
         f"{used_llm[True] / max(1, sum(used_llm.values())):.2f}",
         f"δ̂: Train 의견 {sum(len(x) for fs in ev.values() for x in fs.values())}개의 (방향 − m_LLM) 를 HB 로 · σ_e {r['sig_e']:.2f} · "
         f"R̂ 최대 {r.get('rhat_max', float('nan')):.3f} · 발산 {r.get('divergences')}", "",
         "| 조건 | macro-F1 | 정확도 | 거절 재현 | 거절 예측 수 | 예측 지지/조건부/거절 | 이 조건 − O3 (95% 구간) |", "|---|---|---|---|---|---|---|"]
    out = []
    for c in CONDS:
        s = summarize(rows[c], gold)
        rc, pp = rej(rows[c])
        dist = Counter(x["pred"] for x in rows[c])
        bs = None if c == "O3" else paired_bootstrap(rows[c], rows["O3"], gold)
        bstr = f"{bs[0]:+.3f} [{bs[1]:+.3f}, {bs[2]:+.3f}]" if bs else ""
        L.append(f"| {c} | {s['macro_f1_all']:.3f} | {s['acc_all']:.3f} | {rc:.3f} | {pp} | {dist['지지']}/{dist['조건부']}/{dist['거절']} | {bstr} |")
        out.append({"cond": c, "macro_f1": round(s["macro_f1_all"], 4), "acc": round(s["acc_all"], 4), "rej_recall": round(rc, 4), "rej_pred": pp})
    # θ 훑기 (낙관적 참고)
    L += ["", "## 참고: 조건마다 θ 를 Dev 에서 다시 고르면 (같은 Dev 로 고르고 채점 — 낙관적)", "",
          "| 조건 | 가장 좋은 θ | macro-F1 | 거절 재현 |", "|---|---|---|---|"]
    for c in CONDS:
        best = None
        for t in [x / 100 for x in range(2, 61, 2)]:
            rs = [{"mention_id": i, "pred": cut(u, t), "confidence": "답"} for i, u in Us[c].items()]
            mf = summarize(rs, gold)["macro_f1_all"]
            if best is None or mf > best[1]:
                best = (t, mf, rej(rs)[0])
        L.append(f"| {c} | {best[0]:.2f} | {best[1]:.3f} | {best[2]:.3f} |")
    # θ 를 반에서 고르고 나머지 반에서 채점 (Dev 를 무작위로 반씩, 20번)
    import random
    ids = sorted(gold)
    GRID = [x / 100 for x in range(2, 61, 2)]
    cv = {c: [] for c in CONDS}
    for rep in range(20):
        rnd = random.Random(rep)
        sh = ids[:]
        rnd.shuffle(sh)
        halves = [set(sh[:len(sh) // 2]), set(sh[len(sh) // 2:])]
        for k in (0, 1):
            tr_, te_ = halves[k], halves[1 - k]
            for c in CONDS:
                tb = max(GRID, key=lambda t: summarize([{"mention_id": i, "pred": cut(Us[c][i], t), "confidence": "답"} for i in tr_], gold)["macro_f1_all"])
                rs = [{"mention_id": i, "pred": cut(Us[c][i], tb), "confidence": "답"} for i in te_]
                cv[c].append((summarize(rs, gold)["macro_f1_all"], rej(rs)[0], tb))
    import numpy as np
    L += ["", "## θ 를 Dev 절반에서 고르고 나머지 절반에서 채점 (무작위 반 나누기 20번 × 2) — 정직한 비교", "",
          "| 조건 | macro-F1 평균 | − O3 평균 (반복 중 O3 보다 높은 비율) | 거절 재현 평균 | 고른 θ 중앙값 |", "|---|---|---|---|---|"]
    for c in CONDS:
        mf = np.array([x[0] for x in cv[c]])
        d0 = mf - np.array([x[0] for x in cv["O3"]])
        L.append(f"| {c} | {mf.mean():.3f} | {'' if c == 'O3' else f'{d0.mean():+.3f} ({(d0 > 0).mean():.0%})'} | "
                 f"{np.mean([x[1] for x in cv[c]]):.3f} | {np.median([x[2] for x in cv[c]]):.2f} |")
    # 속성별 기준점 퍼짐
    L += ["", "## 속성별 기준점 퍼짐 σ_f (사람마다 같은 대상을 얼마나 다르게 느끼나) — 의견 20개 이상인 속성, 큰 순", "",
          "| 분야 | 속성 | + / − | 의견 수 | 사람 수 | μ_f (평균 치우침) | σ_f | κ_f |", "|---|---|---|---|---|---|---|---|"]
    nf, pf = Counter(), Counter()
    for p, fs in ev.items():
        for f, x in fs.items():
            nf[f] += len(x)
            pf[f] += 1
    dom_of = {c: dm for dm, v in cb["domains"].items() for c in [x["id"] for x in (v["categories"] if isinstance(v, dict) else v)]}
    for f in sorted([f for f in r["sigma"] if nf[f] >= 20], key=lambda f: -r["sigma"][f]):
        c = info[f]
        L.append(f"| {dom_of.get(f, '')} | {c['name']} | {c.get('plus', '')} / {c.get('minus', '')} | {nf[f]} | {pf[f]} | "
                 f"{r['mu'][f]:+.2f} | {r['sigma'][f]:.2f} | {r['kappa'][f]:.1f} |")
    open(os.path.join(d, "llm_m_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(os.path.join(d, "llm_m_t6.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\n".join(L))


GRID = [x / 100 for x in range(2, 61, 2)]


def holdout_report(d, gold0, Us, CONDS, dev, n_m, n_need, used_llm):
    """Holdout 채점. θ 는 조건마다 Dev 전체에서 macro-F1 이 가장 좋은 값 (Holdout 은 보지 않음).
    정답·상식 판정·④ 는 cs_split_t6.py 와 같은 파일에서 (eval_t6_rows.csv · commonsense/)."""
    import glob
    from ftcommon import read_jsonl
    dg = dev["gold"]
    th = {}
    for c in CONDS:
        th[c] = max(GRID, key=lambda t: summarize([{"mention_id": i, "pred": cut(u, t), "confidence": "답"}
                                                    for i, u in dev["U"][c].items()], dg)["macro_f1_all"])
    rows_csv = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows_csv}
    stage = {r["질의 ID"]: r["본인 경험 단계"] for r in rows_csv}
    mism = sum(gold0.get(q) != g for q, g in gold.items())
    iq = json.load(open(os.path.join(d, "commonsense", "item_queries.json"), encoding="utf-8"))
    cs = {}
    for f in sorted(glob.glob(os.path.join(d, "commonsense", "S_*.out.jsonl"))):
        for x in read_jsonl(f):
            for q in iq[str(x["i"])]:
                cs[q] = x["clarity"]
    preds = {}
    for x in read_jsonl(os.path.join(d, "predictions_t6.jsonl")):
        if x["cond"] in ("MAJ", "O3"):
            preds.setdefault(x["cond"] + " (기존)", []).append(x)
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        preds.setdefault(x["cond"], []).append(x)
    o3l = os.path.join(d, "predictions_t6_o3llm.jsonl")
    if os.path.exists(o3l):
        preds["O3→LLM"] = read_jsonl(o3l)
    for c in CONDS:
        preds[f"{c} θ{th[c]:.2f}"] = [{"mention_id": i, "pred": cut(u, th[c]), "confidence": "답"} for i, u in Us[c].items() if i in gold]
    NEW = f"O3+LLMm+δ개인 θ{th['O3+LLMm+δ개인']:.2f}"
    order = ["MAJ (기존)", "B0-인구", "B1-RAG+분포", "O3→LLM", "O3 (기존)"] + [f"{c} θ{th[c]:.2f}" for c in CONDS]
    order = [c for c in order if c in preds]
    REFS = [c for c in ["O3 (기존)", "B1-RAG+분포", "O3→LLM"] if c in preds]

    def table(ids, title):
        ids = set(ids)
        gd = Counter(gold[q] for q in ids)
        L = ["", f"## {title} — 질의 {len(ids)}개", "", f"정답 지지/조건부/거절 {gd['지지']}/{gd['조건부']}/{gd['거절']}", "",
             "| 조건 | n | macro-F1 | 정확도 | 거절 재현 (맞힘/예측) | " + " | ".join(f"새 조건 − {r}" for r in REFS) + " |",
             "|" + "---|" * (5 + len(REFS))]
        new = [x for x in preds[NEW] if x["mention_id"] in ids]
        for c in order:
            rs = [x for x in preds[c] if x["mention_id"] in ids]
            if not rs:
                continue
            sm = summarize(rs, gold)
            tp = sum(x["pred"] == "거절" and gold[x["mention_id"]] == "거절" for x in rs)
            pp = sum(x["pred"] == "거절" for x in rs)
            gp = sum(gold[x["mention_id"]] == "거절" for x in rs)
            cells = []
            for r in REFS:
                if c != r:
                    cells.append("")
                    continue
                bs = paired_bootstrap(new, rs, gold)
                cells.append(f"{bs[0]:+.3f} [{bs[1]:+.3f}, {bs[2]:+.3f}]" if bs else "")
            L.append(f"| {c} | {len(rs)} | {sm['macro_f1_all']:.3f} | {sm['acc_all']:.3f} | {tp / gp if gp else 0:.3f} ({tp}/{pp}) | " + " | ".join(cells) + " |")
        return L

    asked = {x["mention_id"] for x in preds.get("B1-RAG+분포", [])}
    clear = {q for q, v in cs.items() if v == "뚜렷"}
    weak = {q for q, v in cs.items() if v != "뚜렷"}
    s4 = {q for q in gold if stage.get(q) == "④"}
    L = ["# T6 LLM-m + δ — Holdout (cc62)", "",
         f"Holdout 질의 {len(gold)} · θ 는 조건마다 Dev 에서 고른 값 (" + ", ".join(f"{c} {th[c]:.2f}" for c in CONDS) + ") — Holdout 으로 고르지 않음",
         f"m_LLM: (대상,속성) {n_m}/{n_need} 값 · Claude 서브에이전트, 사람 검수 없음 · 질의 계산에서 m_LLM 을 쓴 속성 비율 "
         f"{used_llm[True] / max(1, sum(used_llm.values())):.2f} · δ̂ 는 Train 만으로 (Dev 실행과 같은 HB)",
         f"정답은 eval_t6_rows.csv (make_queries 정답과 다른 질의 {mism}개) · '새 조건' = {NEW} · 붓스트랩 2,000번 seed 0 (같은 질의끼리)",
         "B1-RAG+분포 · O3→LLM 은 표본 620 + ④ 전수 = 688 질의만 물었다 (그 칸의 n 이 작음)"]
    L += table(gold, "전체")
    L += table(asked, "B1-RAG+분포 · O3→LLM 을 물은 질의 (모든 조건 같은 질의)")
    L += table(clear & asked, "상식 뚜렷 × 물은 질의")
    L += table(weak & asked, "상식 약함·없음 (개인차 시험대) × 물은 질의")
    L += table(s4 & weak, "④ 그 분야를 말한 적 없음 × 상식 약함·없음")
    open(os.path.join(d, "llm_m_t6_holdout.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
