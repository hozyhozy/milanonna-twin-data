#!/usr/bin/env python3
"""ASQP 방식 3단계 평가 (12/07) — 입장 3분류 대신, 정답 발화의 (A 범주, 감성) 묶음을 얼마나 맞히나.

.venv-st/bin/python experiments/fittwin/asqp_t6.py --run as5

왜
  - 3분류(지지 · 조건부 · 거절)는 모든 오차가 한 점수에 섞인다. ASQP(Zhang 외 2021)처럼 의견 묶음을 쪼개 보면
    '무엇을 따질지'와 '좋다 · 싫다'를 어디서 틀리는지 따로 보인다.
  - ASQP 는 정확도가 아니라 묶음 단위 정밀도 · 재현율 · F1 (모든 칸이 같아야 정답)을 쓴다. ③ 이 그 방식이다.
정답 = Holdout 질의(입장 상자)의 의견 중 A 범주가 붙은 것. LLM 추출이다 (사람 확인 전). API 를 부르지 않는다.
  ① 무엇을 말할까   질의(사람, 대상)마다 A 범주 집합 예측 → 미시 P · R · F1. 상위 k 개, k 는 Dev 에서 고름
       B-분야   그 분야에서 모두가 많이 말한 범주       B-사람   그 사람이 그 분야에서 많이 말한 범주
       O3-π     O3 의 π (관련 의견에서 범주 비중)
  ② 어떻게 말할까   정답 의견(범주가 주어짐)마다 감성 ± 예측 → 정확도 · macro-F1 · '싫다' F1
       늘 좋다 · 사람 평균(그 사람의 그 범주 감성 평균) · 남들 평균 · O3(m × β̂, 방향 모름)
       β̂ × 방향(방향 앎 = 정답 의견의 축 끝. 축 방식에서만 뜻이 있음. 평가 축이면 방향 ≈ 감성이라 순환적) · 방향만(순환 확인용)
  ③ 묶음 (범주, 감성)  ①의 범주 + ②의 감성 → 미시 P · R · F1 (ASQP 방식, 두 칸 모두 같아야 정답)
       기준 = B-분야 + 늘 좋다 · 사람 = B-사람 + 사람 평균 · O3 = O3-π + O3
  --base (12/08): 바탕(LLM-m + δ개인) 감성 = sgn(m × β̂), m = clip((m_LLM 또는 O3 m) + δ개인) (llm_m_t6.py 와 같은 m).
       ③ 은 O3-π 범주 + 이 감성. ② 정답 범주 · ③ 범주에 m_LLM 이 아직 없으면 llm_m_t6.py 와 같은 질문으로 물어
       llm_m_cache.json 에 더한다 (사람 정보 없음, CLAUDE_RELAY 면 서브에이전트). 결과 asqp_t6_base.md
  --base-tau (12/08): --base 에 더해 (a) '점수 s = m × β̂ < −τ 면 싫다' 의 τ 를 Dev ② macro-F1 로 고른 행(O3 τ · 바탕 τ)과
       (b) μ_f(언급 편향)를 빼지 않은 m = clip(m_LLM + δ̂) 의 '바탕+μ' (τ 0 · Dev τ). Dev 질의의 빠진 m_LLM 도 채운다. 결과 asqp_t6_base2.md
출력: run 폴더 asqp_t6.md (새 파일. 있으면 멈춤, --force)
"""
import argparse, csv, json, os, random, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, T6_PARAMS  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from metrics import macro_f1  # noqa: E402
from diag_t6 import f1_of  # noqa: E402

KS = [1, 2, 3, 4, 5, 6]
SENT_M = ["늘 좋다", "사람 평균", "남들 평균", "O3 (m×β̂)", "β̂×방향", "방향만"]
BASE = "바탕 (m_LLM+δ개인)×β̂"
O3_T, BASE_T, BMU, BMU_T = "O3 τ", "바탕 τ", "바탕+μ", "바탕+μ τ"                  # --base-tau 변형
TAUS = [round(-0.2 + 0.01 * i, 2) for i in range(71)]                                 # −0.20 … +0.50


def sgn(x):
    return 1 if x is not None and x >= 0 else -1


def gold_ops(q):
    return [o for o in q.get("opinions") or [] if o.get("cat")]


def prf(pairs):
    """pairs = [(예측 집합, 정답 집합)] → 미시 P · R · F1."""
    tp = sum(len(p & g) for p, g in pairs)
    np_, ng = sum(len(p) for p, _ in pairs), sum(len(g) for _, g in pairs)
    P = tp / np_ if np_ else 0.0
    R = tp / ng if ng else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def fill_mllm(d, hq, cb, model, o3cats):
    """바탕용 m_LLM: ② 정답 범주와 ③ O3-π 범주 중 llm_m_cache.json 에 없는 (대상, 속성)만 llm_m_t6.py 와 같은 질문으로 묻는다.
    정답 의견의 감성·방향은 질문에 넣지 않는다 (대상 이름 · 종류 · 분야 · 속성 ID 만). 반환: ({키: m_LLM}, {(사람, 범주): δ개인})"""
    from llm_m_t6 import SYSTEM as MSYS, user_text, CHUNK
    from ftcommon import get_llm, parse_json
    from concurrent.futures import ThreadPoolExecutor
    info = {c["id"]: c for v in cb["domains"].values() for c in (v["categories"] if isinstance(v, dict) else v)}
    cpath = os.path.join(d, "llm_m_cache.json")
    cache = {(x["topic"], x["kind"], x["domain"], x["cat"]): x["m_llm"] for x in read_json(cpath)}
    need = defaultdict(set)
    for q in hq:
        fs = {o["cat"] for o in gold_ops(q)} | set(o3cats(q))
        for f in fs:
            if f in info and (q["topic"], q["kind"], q["domain"], f) not in cache:
                need[(q["topic"], q["kind"], q["domain"])].add(f)
    bydom = defaultdict(list)
    for (t, kind, dom), fs in sorted(need.items()):
        bydom[dom].append((t, kind, sorted(fs)))
    jobs = [(dom, [(f"T{j + 1:02d}", t, kind, fs) for j, (t, kind, fs) in enumerate(lst[i:i + CHUNK])])
            for dom, lst in sorted(bydom.items()) for i in range(0, len(lst), CHUNK)]
    print(f"바탕 m_LLM: 새로 물을 (대상, 속성) {sum(len(v) for v in need.values())} · 질문 {len(jobs)}", flush=True)
    if jobs:
        llm = get_llm("judge")
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda job: (job, llm.chat(MSYS, user_text(job[0], job[1], info), temperature=0.0, seed=0, json_mode=True)[0]), jobs))
        empty = 0
        for (dom, items), txt in res:
            j = parse_json(txt) or {}
            for k, t, kind, fs in items:
                row = j.get(k)
                if not isinstance(row, dict):
                    empty += len(fs)
                    continue
                for f in fs:
                    v = row.get(f)
                    cache[(t, kind, dom, f)] = float(v) if isinstance(v, (int, float)) and -1.0 <= v <= 1.0 else None
        json.dump([{"topic": t, "kind": k, "domain": dm, "cat": f, "m_llm": v} for (t, k, dm, f), v in sorted(cache.items())],
                  open(cpath, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        if empty:
            raise SystemExit(f"답 없는 (대상, 속성) {empty}개. 릴레이 답을 채운 뒤 다시 실행하세요.")
    dj = read_json(os.path.join(d, "llm_m_delta.json"))
    dper = {(x["person"], x["cat"]): x["delta"] - dj["mu"].get(x["cat"], 0.0) for x in dj["delta"]}
    dfull = {(x["person"], x["cat"]): x["delta"] for x in dj["delta"]}                  # δ̂ (본인 n>0) — 없으면 μ_f
    return {k: v for k, v in cache.items() if v is not None}, dper, dfull, dj["mu"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000, help="부트스트랩 횟수")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--llm", action="store_true",
                    help="LLM 기준선(asqp_llm_t6.py 의 predictions_asqp_llm.jsonl)을 표에 넣고 asqp_t6_llm.md 로 쓴다")
    ap.add_argument("--dump", action="store_true",
                    help="질의별 (범주, 감성) 답을 asqp_rows_t6.jsonl 로 쓴다 (보고서 예시용). md 가 이미 있으면 md 는 그대로 둔다")
    ap.add_argument("--o3llm", action="store_true",
                    help="--llm 에 더해 온톨로지→LLM(asqp_o3llm_t6.py 의 predictions_asqp_o3llm.jsonl)도 넣고 asqp_t6_o3llm.md 로 쓴다")
    ap.add_argument("--base-tau", action="store_true",
                    help="--base 에 τ(Dev 에서 고름) · μ_f 변형을 더해 asqp_t6_base2.md 로 쓴다")
    ap.add_argument("--base", action="store_true",
                    help="바탕(LLM-m + δ개인) 감성을 더하고 asqp_t6_base.md 로 쓴다 (--o3llm 과 함께 쓰면 LLM 조건도 넣음)")
    a = ap.parse_args()
    d = run_dir(a.run)
    a.llm = a.llm or a.o3llm
    a.base = a.base or a.base_tau
    out = os.path.join(d, "asqp_t6_base2.md" if a.base_tau else "asqp_t6_base.md" if a.base else "asqp_t6_o3llm.md" if a.o3llm else "asqp_t6_llm.md" if a.llm else "asqp_t6.md")
    if a.base:
        SENT_M.append(BASE)
    if a.base_tau:
        SENT_M.extend([O3_T, BASE_T, BMU, BMU_T])
    LP = defaultdict(dict)                                                           # LLM 조건 → 질의 → {cats, sent}
    if a.llm:
        from ftcommon import read_jsonl
        for x in read_jsonl(os.path.join(d, "predictions_asqp_llm.jsonl")):
            LP[x["cond"]][x["mention_id"]] = x
        if a.o3llm:
            for x in read_jsonl(os.path.join(d, "predictions_asqp_o3llm.jsonl")):
                LP[x["cond"]][x["mention_id"]] = x
    LLM = list(LP)
    if os.path.exists(out) and not a.force and not a.dump:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    kind = {}
    if cb.get("axis"):
        for dom, v in cb["domains"].items():
            for c in (v["categories"] if isinstance(v, dict) else v):
                if c.get("kind"):
                    kind[c["id"]] = c["kind"]
    P = dict(T6_PARAMS)
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    dq = [q for q in make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ") if gold_ops(q)]
    hq_all = make_queries(d, persons, amap, classes)
    hq = [q for q in hq_all if gold_ops(q)]
    ts = TextSim([x for b in boxes + dq + hq_all for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts={"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0})

    # Train 빈도 · 감성 평균
    dom_cnt, per_cnt = defaultdict(Counter), defaultdict(Counter)
    s_per, s_all = defaultdict(list), defaultdict(list)
    for b in boxes:
        for o in b.get("opinions") or []:
            f = o.get("cat")
            if not f:
                continue
            dom_cnt[b["domain"]][f] += 1
            per_cnt[(b["holder"], b["domain"])][f] += 1
            if o.get("sentiment") in (1, -1):
                s_per[(b["holder"], f)].append(o["sentiment"])
                s_all[f].append((b["holder"], o["sentiment"]))

    def top(cnt, k, fallback=None):
        r = [f for f, _ in cnt.most_common(k)]
        if fallback is not None and len(r) < k:
            r += [f for f, _ in fallback.most_common(k + len(r)) if f not in r][: k - len(r)]
        return set(r)

    cache = {}

    def model(q):
        if q["id"] not in cache:
            p = q["holder"]
            pi, m, _, _ = tw.votes(p, q["topic"], q["kind"], q["domain"], True)
            cache[q["id"]] = (pi, m, {})
        return cache[q["id"]]

    def beta(q, f):
        bc = model(q)[2]
        if f not in bc:
            bc[f] = tw.beta(q["holder"], f, q["domain"], "cv")[0]
        return bc[f]

    def cats_pred(q, meth, k):
        dom, p = q["domain"], q["holder"]
        if meth in LP:                                                               # LLM: 고른 범주 3개 (k 고정)
            return {f for f, _ in LP[meth][q["id"]]["cats"]}
        if meth == "B-분야":
            return top(dom_cnt[dom], k)
        if meth == "B-사람":
            return top(per_cnt[(p, dom)], k, dom_cnt[dom])
        pi = model(q)[0]
        return set(sorted(pi, key=pi.get, reverse=True)[:k])

    def sent_pred(q, f, meth, dirn=None):
        p = q["holder"]
        if meth in LP:                                                               # LLM: 범주가 주어진 질문(②)의 답, 빠지면 좋다
            return LP[meth][q["id"]]["sent"].get(f, 1)
        if meth == "늘 좋다":
            return 1
        if meth == "사람 평균":
            v = s_per.get((p, f))
            if v:
                return sgn(sum(v) / len(v))
            allp = [s for (pp, ff), vv in s_per.items() if pp == p for s in vv]
            return sgn(sum(allp) / len(allp)) if allp else 1
        if meth == "남들 평균":
            v = [s for h, s in s_all.get(f, []) if h != p]
            return sgn(sum(v) / len(v)) if v else 1
        if meth == "O3 (m×β̂)":
            m, b = model(q)[1].get(f), beta(q, f)
            return sgn(m * b) if m is not None and b is not None else 1
        if meth == BASE:
            m, b = mbase(q, f), beta(q, f)
            return sgn(m * b) if m is not None and b is not None else 1
        if meth in (O3_T, BASE_T, BMU, BMU_T):                                       # 점수 s < −τ 면 싫다 (τ 0 이면 위와 같은 규칙)
            s = score(q, f, meth)
            return 1 if s is None else (-1 if s < -TAU.get(meth, 0.0) else 1)
        if meth == "β̂×방향":
            b = beta(q, f)
            return sgn(b * dirn) if b is not None and dirn in (1, -1) else 1
        if meth == "방향만":
            return dirn if dirn in (1, -1) else 1

    TAU = {}
    if a.base:
        mllm, dper, dfull, mu = fill_mllm(d, hq + (dq if a.base_tau else []), cb, model, lambda q: cats_pred(q, "O3-π", 3))

        def mbase(q, f, withmu=False):
            ml = mllm.get((q["topic"], q["kind"], q["domain"], f))
            m0 = ml if ml is not None else model(q)[1].get(f)
            dl = dfull.get((q["holder"], f), mu.get(f, 0.0)) if withmu else dper.get((q["holder"], f), 0.0)
            return None if m0 is None else max(-1.0, min(1.0, m0 + dl))

        def score(q, f, meth):
            b = beta(q, f)
            m = model(q)[1].get(f) if meth == O3_T else mbase(q, f, withmu=meth in (BMU, BMU_T))
            return None if m is None or b is None else m * b

    if a.base_tau:                                                                    # τ 를 Dev ② macro-F1(모든 의견)로
        dops = [(q, o) for q in dq for o in gold_ops(q) if o.get("sentiment") in (1, -1)]
        dg = [o["sentiment"] for _, o in dops]
        for meth in (O3_T, BASE_T, BMU_T):
            sc = [score(q, o["cat"], meth) for q, o in dops]
            TAU[meth] = max(TAUS, key=lambda t: (round(macro_f1(dg, [1 if s is None else (-1 if s < -t else 1) for s in sc], labels=(1, -1)), 6), -abs(t)))
        print("Dev 에서 고른 τ:", TAU, "· Dev 의견", len(dg), flush=True)

    rows = {r["질의 ID"]: r for r in csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig"))}
    unseen = lambda q: rows.get(q["id"], {}).get("처음 보는 대상") == "예"

    # ① k 를 Dev 에서
    CM = ["B-분야", "B-사람", "O3-π"]
    kbest = {}
    for meth in CM:
        kbest[meth] = max(KS, key=lambda k: (round(prf([(cats_pred(q, meth, k), {o["cat"] for o in gold_ops(q)}) for q in dq])[2], 6), -k))

    L = ["# ASQP 방식 3단계 평가 (asqp_t6.py)", "",
         f"- run `{a.run}` · 정답 = Holdout 질의의 의견 중 A 범주가 붙은 것 (LLM 추출, 사람 확인 전). API 없음.",
         f"- Holdout 질의 {len(hq_all)} 중 A 범주 의견이 있는 질의 {len(hq)} (처음 보는 대상 {sum(unseen(q) for q in hq)}) · Dev {len(dq)} (k 고르기)",
         "- 점수는 ASQP 처럼 묶음 단위 미시 정밀도(P) · 재현율(R) · F1. ② 는 범주가 주어진 감성 맞히기라 정확도 · macro-F1 도 쓴다.",
         "- Dev 에서 고른 k: " + " · ".join(f"{m} {kbest[m]}" for m in CM), ""]
    if a.base:
        gk = [(q["topic"], q["kind"], q["domain"], o["cat"]) for q in hq for o in gold_ops(q) if o.get("sentiment") in (1, -1)]
        L.insert(-1, f"- 바탕 = (m_LLM + δ개인) × β̂ — m_LLM 은 Claude 서브에이전트(사람 정보 없음, 사람 검수 없음), 없으면 O3 m. "
                 f"② 정답 의견 중 m_LLM 값이 있는 것 {sum(k in mllm for k in gk)}/{len(gk)} · δ개인 = δ̂ − μ_f (llm_m_delta.json)")
    if a.base_tau:
        L.insert(-1, "- τ 변형: 점수 s = m × β̂ 가 −τ 보다 작으면 싫다 (τ 0 = 부호 규칙). τ 는 Dev 질의의 ② macro-F1(모든 의견)로 −0.20…+0.50 에서 고름: "
                 + " · ".join(f"{k} {v:+.2f}" for k, v in TAU.items())
                 + " · 바탕+μ = m 에 μ_f(속성 평균 치우침, 언급 편향)를 빼지 않음: clip(m_LLM + δ̂), δ̂ 는 본인 의견 없으면 μ_f")
    stage = lambda q: rows.get(q["id"], {}).get("본인 경험 단계", "")
    gold_st = lambda q: rows.get(q["id"], {}).get("정답", "")
    # 입장 3분류에서 거절은 드물고 O3 가 거의 못 맞힌다 → 거절 질의 안의 '싫다' 의견은 맞히는지 따로 본다
    subsets = [("전체", lambda q: True), ("처음 보는 대상", unseen),
               ("정답 입장이 거절인 질의", lambda q: gold_st(q) == "거절"),
               ("정답 입장이 지지·조건부인 질의", lambda q: gold_st(q) in ("지지", "조건부")),
               ("④ 그 분야를 말한 적 없음", lambda q: stage(q) == "④")]
    if "B1-RAG+분포" in LP:                                                         # B1 은 표본 + ④ 만 물었다 → 그 질의에서 모두 비교
        subsets.append(("B1-RAG+분포 를 물은 질의 (표본 + ④)", lambda q: q["id"] in LP["B1-RAG+분포"]))
    if LLM:
        L.insert(-1, "- LLM 기준선 (asqp_llm_t6.py, Claude 서브에이전트): " + " · ".join(LLM)
                 + " — ① 범주 3개(k 고정)와 감성을 직접 냄, ② 는 정답 범주를 보여 주고 감성만 따로 물음. 그 조건을 물은 질의가 다 있는 표에만 넣는다"
                 + (" · O3→LLM (asqp_o3llm_t6.py) = 소개 한 줄 + O3 온톨로지 요약(π 상위 범주의 m · β̂ · n)을 받고 빈칸 문장으로 답함, B1 과 같은 질의" if a.o3llm else ""))

    for name, flt in subsets:
        qs = [q for q in hq if flt(q)]
        if not qs:
            continue
        lm = [c for c in LLM if all(q["id"] in LP[c] for q in qs)]                    # 이 질의를 모두 물은 LLM 조건
        CMs, SMs = CM + lm, SENT_M + lm
        kb = {**kbest, **{c: 3 for c in lm}}
        TRI = [("기준", "B-분야", "늘 좋다"), ("사람", "B-사람", "사람 평균")] + [(c, c, c) for c in lm] + [("O3", "O3-π", "O3 (m×β̂)")]
        if a.base:
            TRI.append(("바탕", "O3-π", BASE))
        if a.base_tau:
            TRI += [(x, "O3-π", x) for x in (O3_T, BASE_T, BMU, BMU_T)]
        if a.dump and name == "전체":                                                 # 질의별 답 (LLM 답은 predictions 파일에 따로 있음)
            dump = []
            for q in qs:
                pi, mm = model(q)[0], model(q)[1]
                o3c = sorted(cats_pred(q, "O3-π", kb["O3-π"]), key=lambda f: -pi.get(f, 0))
                dump.append({"id": q["id"],
                             "gold": [[o["cat"], o["sentiment"]] for o in gold_ops(q) if o.get("sentiment") in (1, -1)],
                             "기준": [[f, sent_pred(q, f, "늘 좋다")] for f in sorted(cats_pred(q, "B-분야", kb["B-분야"]))],
                             "사람": [[f, sent_pred(q, f, "사람 평균")] for f in sorted(cats_pred(q, "B-사람", kb["B-사람"]))],
                             "O3": [[f, sent_pred(q, f, "O3 (m×β̂)"), round(pi.get(f, 0), 3),
                                     None if mm.get(f) is None else round(mm[f], 3),
                                     None if beta(q, f) is None else round(beta(q, f), 3)] for f in o3c]})
            with open(os.path.join(d, "asqp_rows_t6.jsonl"), "w", encoding="utf-8") as fh:
                for r in dump:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print("→", os.path.join(d, "asqp_rows_t6.jsonl"), len(dump))
        L += [f"## {name} (질의 {len(qs)})", "", "### ① 무엇을 말할까 — A 범주 집합", "",
              "| 방법 | k | P | R | F1 |", "|---|---|---|---|---|"]
        for meth in CMs:
            Pp, R, F = prf([(cats_pred(q, meth, kb[meth]), {o["cat"] for o in gold_ops(q)}) for q in qs])
            L.append(f"| {meth} | {kb[meth]} | {Pp:.3f} | {R:.3f} | {F:.3f} |")
        # ②
        ops = [(q, o) for q in qs for o in gold_ops(q) if o.get("sentiment") in (1, -1)]
        groups = [("모든 의견", ops)]
        if kind:
            for kd in ("취향", "품질"):
                groups.append((f"{kd} 축 의견", [(q, o) for q, o in ops if kind.get(o["cat"]) == kd]))
        for gname, gops in groups:
            g = [o["sentiment"] for _, o in gops]
            if not g:
                continue
            gc = Counter(g)
            L += ["", f"### ② 어떻게 말할까 — {gname} {len(g)}개 (좋다 {gc[1]} · 싫다 {gc[-1]})", "",
                  "| 방법 | 정확도 | macro-F1 | 좋다 F1 | 싫다 F1 | 예측 싫다 수 |", "|---|---|---|---|---|---|"]
            for meth in SMs:
                pr = [sent_pred(q, o["cat"], meth, o.get("dir")) for q, o in gops]
                acc = sum(x == y for x, y in zip(g, pr)) / len(g)
                L.append(f"| {meth} | {acc:.3f} | {macro_f1(g, pr, labels=(1, -1)):.3f} | {f1_of(g, pr, 1):.3f} | {f1_of(g, pr, -1):.3f} | {pr.count(-1)} |")
        # ③
        L += ["", "### ③ 묶음 (A 범주, 감성) — ASQP 방식", "", "| 방법 | 범주 + 감성 | P | R | F1 |", "|---|---|---|---|---|"]
        for lab, cm, sm in TRI:
            pairs = []
            for q in qs:
                pred = ({tuple(x) for x in LP[cm][q["id"]]["cats"]} if cm in LP
                        else {(f, sent_pred(q, f, sm)) for f in cats_pred(q, cm, kb[cm])})
                gold = {(o["cat"], o["sentiment"]) for o in gold_ops(q) if o.get("sentiment") in (1, -1)}
                pairs.append((pred, gold))
            Pp, R, F = prf(pairs)
            L.append(f"| {lab} | {cm + ' (범주·감성 한 번에)' if cm in LP else cm + ' + ' + sm} | {Pp:.3f} | {R:.3f} | {F:.3f} |")
        # 차이의 95% 신뢰구간: 질의를 다시 뽑는 부트스트랩 (한 질의의 의견들은 함께 뽑힘)
        cat_p = {m: [(cats_pred(q, m, kb[m]), {o["cat"] for o in gold_ops(q)}) for q in qs] for m in CMs}
        tup = {}
        for lab, cm, sm in TRI:
            tup[lab] = [({tuple(x) for x in LP[cm][q["id"]]["cats"]} if cm in LP else {(f, sent_pred(q, f, sm)) for f in cats_pred(q, cm, kb[cm])},
                         {(o["cat"], o["sentiment"]) for o in gold_ops(q) if o.get("sentiment") in (1, -1)}) for q in qs]
        sent_q = {}                                                                  # 그룹 → 방법 → 질의별 [(정답, 예측)]
        for gname, gops in groups:
            idx = {id(q): i for i, q in enumerate(qs)}
            sent_q[gname] = {m: [[] for _ in qs] for m in SMs}
            for q, o in gops:
                for m in SMs:
                    sent_q[gname][m][idx[id(q)]].append((o["sentiment"], sent_pred(q, o["cat"], m, o.get("dir"))))

        def mf(rows):
            g = [x for r in rows for x, _ in r]
            p = [y for r in rows for _, y in r]
            return macro_f1(g, p, labels=(1, -1)) if g else 0.0
        comps = [("① F1", "O3-π − B-사람", lambda I: prf([cat_p["O3-π"][i] for i in I])[2] - prf([cat_p["B-사람"][i] for i in I])[2]),
                 ("① F1", "O3-π − B-분야", lambda I: prf([cat_p["O3-π"][i] for i in I])[2] - prf([cat_p["B-분야"][i] for i in I])[2])]
        comps += [("① F1", f"O3-π − {c}", lambda I, c=c: prf([cat_p["O3-π"][i] for i in I])[2] - prf([cat_p[c][i] for i in I])[2]) for c in lm]
        HY = "O3→LLM"                                                                # 온톨로지→LLM 을 다른 LLM 조건과 바로 비교
        hy_vs = [c for c in lm if c != HY] if HY in lm else []
        comps += [("① F1", f"{HY} − {c}", lambda I, c=c: prf([cat_p[HY][i] for i in I])[2] - prf([cat_p[c][i] for i in I])[2]) for c in hy_vs]
        for gname, _ in groups:
            if not any(sent_q[gname]["늘 좋다"]):
                continue
            S = sent_q[gname]
            comps += [(f"② macro-F1 · {gname}", "O3 − 늘 좋다", lambda I, S=S: mf([S["O3 (m×β̂)"][i] for i in I]) - mf([S["늘 좋다"][i] for i in I])),
                      (f"② macro-F1 · {gname}", "O3 − 사람 평균", lambda I, S=S: mf([S["O3 (m×β̂)"][i] for i in I]) - mf([S["사람 평균"][i] for i in I])),
                      (f"② macro-F1 · {gname}", "β̂×방향 − 방향만", lambda I, S=S: mf([S["β̂×방향"][i] for i in I]) - mf([S["방향만"][i] for i in I]))]
            comps += [(f"② macro-F1 · {gname}", f"O3 − {c}", lambda I, S=S, c=c: mf([S["O3 (m×β̂)"][i] for i in I]) - mf([S[c][i] for i in I])) for c in lm]
            comps += [(f"② macro-F1 · {gname}", f"{HY} − {c}", lambda I, S=S, c=c: mf([S[HY][i] for i in I]) - mf([S[c][i] for i in I])) for c in hy_vs]
            if a.base:
                comps += [(f"② macro-F1 · {gname}", f"바탕 − {c}", lambda I, S=S, c=c: mf([S[BASE][i] for i in I]) - mf([S[c][i] for i in I]))
                          for c in ["O3 (m×β̂)", "사람 평균"] + lm]
            if a.base_tau:
                comps += [(f"② macro-F1 · {gname}", f"{v} − {c}", lambda I, S=S, v=v, c=c: mf([S[v][i] for i in I]) - mf([S[c][i] for i in I]))
                          for v in (O3_T, BASE_T, BMU, BMU_T) for c in ["O3 (m×β̂)", "사람 평균"] + lm]
        comps += [("③ F1", "O3 − 기준", lambda I: prf([tup["O3"][i] for i in I])[2] - prf([tup["기준"][i] for i in I])[2]),
                  ("③ F1", "O3 − 사람", lambda I: prf([tup["O3"][i] for i in I])[2] - prf([tup["사람"][i] for i in I])[2])]
        comps += [("③ F1", f"O3 − {c}", lambda I, c=c: prf([tup["O3"][i] for i in I])[2] - prf([tup[c][i] for i in I])[2]) for c in lm]
        comps += [("③ F1", f"{HY} − {c}", lambda I, c=c: prf([tup[HY][i] for i in I])[2] - prf([tup[c][i] for i in I])[2]) for c in hy_vs]
        if a.base:
            comps += [("③ F1", f"바탕 − {c}", lambda I, c=c: prf([tup["바탕"][i] for i in I])[2] - prf([tup[c][i] for i in I])[2])
                      for c in ["O3", "사람"] + lm]
        if a.base_tau:
            comps += [("③ F1", f"{v} − {c}", lambda I, v=v, c=c: prf([tup[v][i] for i in I])[2] - prf([tup[c][i] for i in I])[2])
                      for v in (O3_T, BASE_T, BMU, BMU_T) for c in ["O3", "사람"] + lm]
        rng = random.Random(0)
        boots = [[rng.randrange(len(qs)) for _ in qs] for _ in range(a.boot)]
        L += ["", f"### 차이와 95% 신뢰구간 (질의 단위 부트스트랩 {a.boot}회)", "", "| 지표 | 비교 | 차이 | 95% 구간 |", "|---|---|---|---|"]
        for met, lab, fn in comps:
            base = fn(list(range(len(qs))))
            bs = sorted(fn(I) for I in boots)
            lo, hi = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]
            L.append(f"| {met} | {lab} | {base:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        L.append("")
    if a.dump and os.path.exists(out) and not a.force:
        print("md 는 이미 있어 그대로 둠:", out)
        return
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("→", out)


if __name__ == "__main__":
    main()
