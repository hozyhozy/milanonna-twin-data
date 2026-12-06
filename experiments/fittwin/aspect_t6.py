#!/usr/bin/env python3
"""T6 의견 조각 평가 (ASQP 식) — 미리 정한 틀의 칸이 모두 맞아야 맞힌 것으로 센다.

.venv-st/bin/python experiments/fittwin/aspect_t6.py --run mid_yt_theta --persons P01,P02

무엇을 보나
  찬반(지지·조건부·거절)은 eval_t6.py 가 본다. 여기서는 "이 사람이 이 대상에 대해 무엇을, 어느 쪽으로, 어떤 감정으로
  말할까"를 의견 조각 단위로 맞혔는지 본다. ASQP(Zhang et al., 2021)가 (측면 범주, 측면어, 의견어, 극성) 사중항을
  미리 정한 범주 목록 안에서 뽑고, 네 칸이 모두 정답과 같을 때만 맞힌 것으로 세어 정밀도·재현율·F1 을 낸 방식을 따른다.

우리 틀 (의견 조각 하나 = 칸 다섯)
  속성 범주 (A 코드북) · 방향 (+/−) · 감정 (긍정/중립/부정) · 결과 범주 (C 코드북, 없으면 "없음") · 결과 방향 (+/−)
  ASQP 의 측면어·의견어(원문 구절) 칸은 쓰지 않는다 — 트윈은 원문 구절을 내지 않고 사전의 범주로만 답하기 때문.

수준 (칸을 하나씩 늘림, ASQP 의 쌍·삼중항·사중항 비교처럼)
  ① 속성 범주   ② + 방향   ③ + 감정 (주 지표)   ④ + 결과 범주·방향   ⑤ 결과 범주·방향만 (정답에 결과가 있는 질의만)

정답
  Holdout(또는 개발 구간) 발화에서 같은 추출기로 뽑은 의견 → 속성·결과 배정 → 조각 집합 (같은 조각은 하나로)
  배정이 없는 꼬리표는 assign.py 와 같은 지시문으로 배정 (모의 모드는 모의 정답 묶음). reason_t6.py 의 배정(reason_assign.json)이
  있으면 먼저 쓴다. 이 파일의 배정은 aspect_assign.json 에 쌓는다.

예측
  온톨로지 조건 (O1, O2-HB, O3 와 제거 실험): Layer 2 투표의 속성 범주를 비중 π 순으로
    방향   = m(f) 의 부호 (그 대상이 그 속성의 어느 쪽인가)
    감정   = 방향 × β̂(P, f) 의 부호. |방향 × β̂| < ε 이면 중립 (β̂ 가 없으면 중립)
    결과   = 그 속성 범주 의견들의 결과 범주·방향 중 반영 무게(관련도 × Sim) 합이 가장 큰 것
  FREQ: 그 사람이 그 분야 Train 에서 자주 말한 (속성 범주, 방향) — 감정은 평균 감정, 결과는 가장 잦은 결과
  LLM 기준선·온톨로지 문장 (선택): reason_t6.py 가 이미 만든 이유 문장 추출(reason_extract.jsonl)이 있으면 그 의견을 같은 배정으로 조각화
  몇 개를 낼지(상위 k 또는 π 문턱)와 ε 는 조건마다 개발 구간에서 ③ 수준 micro-F1 이 가장 큰 것으로 고른다 (Holdout 은 보지 않음)

채점 (ASQP 와 같음)
  micro: 모든 질의의 조각을 모아 정밀도 = 맞힌 수 / 낸 수, 재현율 = 맞힌 수 / 정답 수, F1 = 2·맞힌 수 / (낸 수 + 정답 수)
  질의별 F1 평균(macro)도 함께. 기준 조건 − 각 조건의 micro-F1 차이는 질의를 복원추출한 부트스트랩 95% 구간
  어디서 틀렸나: 놓친 정답 조각마다 속성 범주를 못 냄 / 범주는 냈는데 방향이 다름 / 방향까지 맞는데 감정이 다름

대상 질의: 정답 의견 중 속성 범주가 배정된 것이 하나 이상인 질의 (reason_t6.py 와 같음)

출력 (run 폴더): aspect_t6.md, aspect_t6_rows.csv, aspect_params.json, aspect_assign.json
"""
import argparse, os, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, write_json, write_csv, get_llm, data_dir, T6_PARAMS, C_GROUP  # noqa: E402
from graph import load_maps  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from infer_t6 import TextSim, TwinV3, make_twins, V3_CONDS  # noqa: E402

ONTO_DEFAULT = ["O1", "O2-HB"] + V3_CONDS                                             # 온톨로지 조건 (기본: v2 두 개 + v3 전부)
LLM_CONDS = ["B0-인구", "B1-RAG", "B1-RAG+분포", "B2-원문", "G3-실명"]                  # reason_t6.py 의 LLM 기준선 이름
LEVELS = [("A", "① 속성 범주"), ("AD", "② +방향"), ("ADS", "③ +감정"), ("ADSC", "④ +결과"), ("C", "⑤ 결과만")]
MAIN = "ADS"                                                                          # 주 지표: 속성 범주·방향·감정 (ASQP 의 범주·극성에 해당하는 칸이 모두 들어감)
RULES = [("top", k) for k in (1, 2, 3, 4)] + [("pi", t) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)]   # 몇 개를 낼지 후보
EPS = (0.0, 0.1, 0.2, 0.3)                                                            # 중립으로 볼 |방향 × β̂| 문턱 후보
SENT = {"긍정": 1, "부정": -1, "중립": 0}
sgn = lambda x: 0 if abs(x) < 1e-9 else (1 if x > 0 else -1)
rname = lambda r: f"상위 {r[1]}개" if r[0] == "top" else f"π ≥ {r[1]:g}"


# ---------------- 조각과 수준 ----------------
def piece(cat, d, s, c_cat=None, c_dir=0):
    """의견 조각 하나 (칸 다섯). 결과가 없으면 결과 방향은 0."""
    return {"cat": cat, "dir": 1 if d >= 0 else -1, "sent": s, "C_cat": c_cat, "C_dir": (1 if c_dir >= 0 else -1) if c_cat else 0}


def proj(t, lv):
    """조각 → 그 수준에서 비교할 칸 묶음 (튜플). ⑤ 결과만 수준에서 결과가 없으면 None (세지 않음)."""
    if lv == "A":
        return (t["cat"],)
    if lv == "AD":
        return (t["cat"], t["dir"])
    if lv == "ADS":
        return (t["cat"], t["dir"], t["sent"])
    if lv == "ADSC":                                                                  # ASQP 의 NULL 처럼 "결과 없음"도 맞혀야 하는 값
        return (t["cat"], t["dir"], t["sent"], t["C_cat"] or "없음", t["C_dir"])
    return (t["C_cat"], t["C_dir"]) if t["C_cat"] else None                           # ⑤


def pset(ts, lv):
    """조각 목록 → 그 수준의 집합 (같은 것은 하나로)."""
    return {x for x in (proj(t, lv) for t in ts) if x is not None}


def counts(pred, gold, lv):
    """(맞힌 수, 낸 수, 정답 수)."""
    P, G = pset(pred, lv), pset(gold, lv)
    return len(P & G), len(P), len(G)


def micro(rows, lv):
    """rows: [(예측 조각, 정답 조각)] → ASQP 식 micro 정밀도·재현율·F1 + 질의별 F1 평균 + 낸 조각 수 평균."""
    c = np.array([counts(p, g, lv) for p, g in rows]) if rows else np.zeros((0, 3))
    tp, npred, ngold = c.sum(axis=0) if len(c) else (0, 0, 0)
    q_f1 = [2 * a / (b + g) for a, b, g in c if b + g > 0]                            # 질의별 F1 (둘 다 비면 셈에서 뺌)
    return {"n": len(rows), "tp": int(tp), "pred": int(npred), "gold": int(ngold),
            "p": tp / npred if npred else 0.0, "r": tp / ngold if ngold else 0.0,
            "f1": 2 * tp / (npred + ngold) if npred + ngold else 0.0,
            "macro": float(np.mean(q_f1)) if q_f1 else 0.0, "n_pred": npred / len(rows) if rows else 0.0}


def boot_micro(ca, cb, n=2000, seed=0):
    """두 조건의 질의별 (맞힌·낸·정답 수) → micro-F1 차이 (a − b) 와 95% 구간 (같은 질의끼리 복원추출)."""
    ca, cb = np.asarray(ca, float), np.asarray(cb, float)
    f = lambda c: 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-12)
    idx = np.random.default_rng(seed).integers(0, len(ca), size=(n, len(ca)))
    d = f(ca[idx].sum(axis=1)) - f(cb[idx].sum(axis=1))
    return float(f(ca.sum(axis=0)) - f(cb.sum(axis=0))), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def errors(pred, gold):
    """놓친 정답 조각마다 어디서 틀렸나 (③ 수준 기준). → Counter."""
    A, AD, ADS = pset(pred, "A"), pset(pred, "AD"), pset(pred, "ADS")
    out = Counter()
    for g in {proj(t, "ADS"): t for t in gold}.values():                              # 정답 조각 (③ 수준에서 하나씩)
        if (g["cat"],) not in A:
            out["범주 못 냄"] += 1
        elif (g["cat"], g["dir"]) not in AD:
            out["방향 다름"] += 1
        elif (g["cat"], g["dir"], g["sent"]) not in ADS:
            out["감정 다름"] += 1
        else:
            out["맞음"] += 1
    return out


def gold_pieces(q):
    """질의의 정답 의견 → 조각 목록 (속성 범주가 배정된 의견만)."""
    return [piece(o["cat"], o.get("dir") or 1, o.get("sentiment") or 0, o.get("C_cat"), o.get("C_dir") or 0)
            for o in q.get("opinions") or [] if o.get("cat")]


def choose(rank, rule, eps):
    """순위 목록 → 낼 조각. rank: [{"cat","pi","dir","s","C_cat","C_dir"}] (π 큰 순). 감정은 |s| < ε 이면 중립."""
    if not rank:
        return []
    kind, v = rule
    keep = rank[:v] if kind == "top" else [x for x in rank if x["pi"] >= v] or rank[:1]   # 문턱을 넘는 게 없으면 1위 하나
    return [piece(x["cat"], x["dir"], 0 if x["s"] is None or abs(x["s"]) < eps else sgn(x["s"]), x["C_cat"], x["C_dir"]) for x in keep]


# ---------------- 배정 (정답·LLM 문장 꼬리표 중 배정이 없는 것) ----------------
class Assigner:
    """속성(A)·결과(C) 꼬리표 → {cat, dir}. 순서: assign.json / assign_c.json → reason_assign.json → aspect_assign.json → 새로 배정."""

    def __init__(self, d, run, amap):
        self.d = d
        self.base_a = (amap or {}).get("map", {})                                     # 도메인 → 꼬리표 → {cat, dir}
        self.base_c = (amap or {}).get("c_map", {})                                   # 결과 꼬리표 → {cat, dir}
        rp = os.path.join(d, "reason_assign.json")                                    # reason_t6.py 가 이미 배정한 것
        ra = read_json(rp) if os.path.exists(rp) else {}
        self.reason_a = {}
        for where in ("gold", "reason"):
            for dom, m in (ra.get(where) or {}).items():
                self.reason_a.setdefault(dom, {}).update(m)
        self.path = os.path.join(d, "aspect_assign.json")
        self.own = read_json(self.path) if os.path.exists(self.path) else {"A": {}, "C": {}}   # 이 파일이 배정한 것 (쌓아 둠)
        self.run = run

    def a(self, dom, t):
        return self.base_a.get(dom, {}).get(t) or self.reason_a.get(dom, {}).get(t) or self.own["A"].get(dom, {}).get(t)

    def c(self, t):
        return self.base_c.get(t) or self.own["C"].get(t)

    def fill(self, a_pairs, c_pairs):
        """a_pairs: [(도메인, 꼬리표, 예)], c_pairs: [(결과 꼬리표, 예)] 중 배정이 없는 것만 배정해서 aspect_assign.json 에 쌓음."""
        from assign import load_book, allowed, assign_llm, USER_C
        need_a = defaultdict(dict)
        for dom, t, ex in a_pairs:
            if t and not self.a(dom, t):
                need_a[dom].setdefault(t, ex)
        need_c = {}
        for t, ex in c_pairs:
            if t and not self.c(t):
                need_c.setdefault(t, ex)
        if need_c and not any(os.path.exists(os.path.join(self.d, f)) for f in ("codebook_c.json", "codebook_c_draft.json")):
            print(f"[경고] 결과 코드북(codebook.py --slot C)이 없어 결과 꼬리표 {len(need_c)}개를 배정하지 않음 → ④·⑤ 수준은 해석하지 않음")
            need_c = {}                                                               # 속성(A) 배정은 계속한다
        if not need_a and not need_c:
            return 0
        try:
            llm = get_llm("tagger")                                                   # 배정할 것이 있을 때만 만듦 (모의 모드면 None)
        except RuntimeError as e:                                                     # API 열쇠가 없으면 배정 없이 계속 (그 꼬리표는 조각에서 빠짐)
            print(f"[경고] 배정할 꼬리표 {sum(len(v) for v in need_a.values()) + len(need_c)}개를 그대로 둠: {e}")
            return 0
        if llm is None:                                                          # 모의 모드: 모의 정답 묶음 ('!' 는 − 쪽)
            dd = data_dir(self.run)
            syn = read_json(os.path.join(dd, "_mock_synonyms.json")) if os.path.exists(os.path.join(dd, "_mock_synonyms.json")) else {}
            syn_c = read_json(os.path.join(dd, "_mock_c_synonyms.json")) if os.path.exists(os.path.join(dd, "_mock_c_synonyms.json")) else {}
            book, _ = load_book(self.d)
            by_a = {c["name"]: c["id"] for cats in book["domains"].values() for c in cats}
            by_c = {}
            if need_c:
                bc, _ = load_book(self.d, "C")
                by_c = {c["name"]: c["id"] for c in bc["domains"].get(C_GROUP, [])}

            def mk(f, by):
                cid = by.get(f.lstrip("!")) if f else None
                return {"cat": cid, "dir": (-1 if f.startswith("!") else 1) if cid else 0}
            for dom, tags in need_a.items():
                for t in tags:
                    self.own["A"].setdefault(dom, {})[t] = mk(syn.get(t), by_a)
            for t in need_c:
                self.own["C"][t] = mk(syn_c.get(t), by_c)
        else:                                                                         # assign.py 와 같은 지시문·같은 닫힌 배정
            book, _ = load_book(self.d)
            for dom, tags in need_a.items():
                self.own["A"].setdefault(dom, {}).update(assign_llm(llm, dom, allowed(book, dom), list(tags.items())))
            if need_c:
                bc, _ = load_book(self.d, "C")
                cats = [c for c in bc["domains"].get(C_GROUP, []) if not c.get("candidate")]
                self.own["C"].update(assign_llm(llm, C_GROUP, cats, list(need_c.items()), user=USER_C))
        write_json(self.path, self.own)
        return sum(len(v) for v in need_a.values()) + len(need_c)

    def merged(self, amap):
        """make_queries 에 넘길 배정표 (기존 + reason_t6 + 이 파일)."""
        doms = set(self.base_a) | set(self.reason_a) | set(self.own["A"])
        return {**(amap or {}), "map": {dom: {**self.own["A"].get(dom, {}), **self.reason_a.get(dom, {}), **self.base_a.get(dom, {})} for dom in doms},
                "c_map": {**self.own["C"], **self.base_c}}


def recs_pairs(recs):
    """추출 기록 → (속성 꼬리표 쌍 목록, 결과 꼬리표 쌍 목록)."""
    a_pairs, c_pairs = [], []
    for r in recs:
        for s in r["ext"]["stances"]:
            for o in s.get("opinions") or []:
                if not o.get("tag"):
                    continue
                a_pairs.append((s.get("domain", "기타"), o["tag"], f"{s['topic']}: {(o.get('phrase') or '')[:30]}"))
                c = o.get("consequence")
                if c and c.get("tag"):
                    c_pairs.append((c["tag"], f"{s['topic']} · {o['tag']}: {(c.get('phrase') or '')[:30]}"))
    return a_pairs, c_pairs


# ---------------- 온톨로지 조건: 순위 목록 ----------------
def onto_rank(tw, cond, q):
    """질의 하나 → π 순 속성 범주 목록 (방향, 감정 점수 s = 방향 × β̂, 결과 범주·방향)."""
    h, dom = q["holder"], q["domain"]
    if isinstance(tw, TwinV3):                                                        # v3: 늘 빌려 씀, Layer 3 은 C·V 이웃 (L3mu 는 μ)
        pi, m, _, lst = tw.votes(h, q["topic"], q["kind"], dom, True)
        how = "hb" if tw.l3 == "mu" else "cv"
    else:                                                                             # v2: O1 은 본인 의견만, O2-HB 는 HB
        pi, m, _, lst = tw.votes(h, q["topic"], q["kind"], dom, cond != "O1")
        how = "own" if cond == "O1" else "hb"
    cvote, seen = defaultdict(lambda: defaultdict(float)), set()                      # 속성 범주 → (결과 범주, 방향) → 무게 합
    for b, _, w in lst:
        if b["id"] in seen:                                                           # 상자마다 한 번 (의견 수만큼 겹치지 않게)
            continue
        seen.add(b["id"])
        for o in b.get("opinions") or []:
            if o.get("cat") and o.get("C_cat"):
                cvote[o["cat"]][(o["C_cat"], 1 if (o.get("C_dir") or 1) >= 0 else -1)] += w
    out = []
    for f, w in sorted(pi.items(), key=lambda t: -t[1]):
        d = 1 if m[f] >= 0 else -1                                                    # 대상이 그 속성의 어느 쪽인가
        bh = tw.beta(h, f, dom, how)[0]                                               # 그 속성의 + 쪽 취향 (없으면 None)
        cc = max(cvote[f].items(), key=lambda kv: kv[1])[0] if cvote[f] else (None, 0)
        out.append({"cat": f, "pi": w, "dir": d, "s": None if bh is None else d * bh, "C_cat": cc[0], "C_dir": cc[1]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--persons", default="", help="이 사람들만 (예: P01,P02). 비우면 관계도의 모든 사람")
    ap.add_argument("--conds", default=",".join(ONTO_DEFAULT), help="온톨로지 조건 (쉼표로)")
    ap.add_argument("--ref", default="O3", help="부트스트랩 기준 조건 (없으면 O2-HB)")
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    a = ap.parse_args()
    d = run_dir(a.run)
    graph = read_json(os.path.join(d, "graph.json"))
    boxes = graph["boxes"]
    persons = {p.strip() for p in a.persons.split(",") if p.strip()} or {b["holder"] for b in boxes}
    classes, amap = load_maps(d)
    from assign import load_book
    book, _ = load_book(d)
    aname = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}   # 속성 범주 이름 (표시용)
    try:
        bc, _ = load_book(d, "C")
        cname = {c["id"]: c["name"] for c in bc["domains"].get(C_GROUP, [])}          # 결과 범주 이름
    except SystemExit:
        cname = {}

    # ---------- 1. 정답 조각: 배정 없는 꼬리표 배정 → 질의 ----------
    asg = Assigner(d, a.run, amap)
    for fn in ["extract_dev.jsonl", "extract_holdout.jsonl"]:
        if not os.path.exists(os.path.join(d, fn)):
            continue
        n = asg.fill(*recs_pairs([r for r in read_jsonl(os.path.join(d, fn)) if r["person"] in persons]))
        print(f"정답 꼬리표 배정 ({fn}): 새로 배정 {n}개")
    mm = asg.merged(amap)
    Qd = {q["id"]: q for q in make_queries(d, persons, mm, classes, fname="extract_dev.jsonl", prefix="DQ")} \
        if os.path.exists(os.path.join(d, "extract_dev.jsonl")) else {}
    Qh = {q["id"]: q for q in make_queries(d, persons, mm, classes, fname="extract_holdout.jsonl", prefix="HQ")}
    Gd = {i: gold_pieces(q) for i, q in Qd.items()}
    Gh = {i: gold_pieces(q) for i, q in Qh.items()}
    ids_d = [i for i in Qd if Gd[i]]                                                  # 정답 조각이 있는 질의만
    ids_h = [i for i in Qh if Gh[i]]
    if not ids_h:
        raise SystemExit("정답 조각이 있는 Holdout 질의가 없습니다 (속성 범주 배정을 확인하세요).")
    print(f"정답 조각이 있는 질의: 개발 구간 {len(ids_d)}/{len(Qd)} · Holdout {len(ids_h)}/{len(Qh)}")

    # ---------- 2. 온톨로지 조건: 질의마다 순위 목록 ----------
    P = dict(T6_PARAMS)
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}
    ts = TextSim([x for b in boxes + list(Qd.values()) + list(Qh.values()) for x in (b["topic"], b["kind"])])
    conds = [c.strip() for c in a.conds.split(",") if c.strip()]
    twins = make_twins(boxes, P, ts, hbo, conds, flat_tags=[b["A_tag"] for b in boxes if b.get("A_tag")], classes=classes)
    conds = [c for c in conds if c in twins]
    rank = {c: {i: onto_rank(twins[c], c, q) for Q in (Qd, Qh) for i, q in Q.items()} for c in conds}

    # FREQ: 사람 × 분야 Train 의견의 (속성 범주, 방향) 빈도, 평균 감정, 가장 잦은 결과
    fq, fs, fc = defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    for b in boxes:
        for o in b.get("opinions") or []:
            if o.get("cat"):
                k = (b["holder"], b["domain"])
                key = (o["cat"], 1 if (o.get("dir") or 1) >= 0 else -1)
                fq[k][key] += 1
                fs[k + key].append(o.get("sentiment") or 0)
                if o.get("C_cat"):
                    fc[k + key][(o["C_cat"], 1 if (o.get("C_dir") or 1) >= 0 else -1)] += 1

    def freq_rank(q):
        k = (q["holder"], q["domain"])
        tot = sum(fq[k].values())
        out = []
        for (f, dd), n in fq[k].most_common():
            cc = fc[k + (f, dd)].most_common(1)[0][0] if fc[k + (f, dd)] else (None, 0)
            out.append({"cat": f, "pi": n / tot, "dir": dd, "s": float(np.mean(fs[k + (f, dd)])), "C_cat": cc[0], "C_dir": cc[1]})
        return out
    rank["FREQ"] = {i: freq_rank(q) for Q in (Qd, Qh) for i, q in Q.items()}
    order = ["FREQ"] + conds

    # ---------- 3. 개발 구간에서 개수 규칙·중립 문턱 고르기 (③ 수준 micro-F1) ----------
    chosen, dev_tab = {}, []
    for c in order:
        best = None
        for r in RULES:
            for e in EPS:
                s = micro([(choose(rank[c][i], r, e), Gd[i]) for i in ids_d], MAIN) if ids_d else {"f1": 0.0, "p": 0.0, "r": 0.0, "n_pred": 0.0}
                dev_tab.append((c, r, e, s))
                if best is None or s["f1"] > best[2] + 1e-9:
                    best = (r, e, s["f1"])
        chosen[c] = best[:2] if ids_d else (("top", 2), 0.0)                          # 개발 구간이 없으면 미리 정한 값 (상위 2개, ε 0)
    write_json(os.path.join(d, "aspect_params.json"),
               {c: {"rule": r[0], "value": r[1], "name": rname(r), "eps": e} for c, (r, e) in chosen.items()}
               | {"source": "개발 구간 ③ 수준(속성 범주·방향·감정) micro-F1 최대 (aspect_t6.py)" if ids_d else "개발 구간 없음 — 미리 정한 값"})
    PR = {c: {i: choose(rank[c][i], *chosen[c]) for i in ids_h} for c in order}

    # ---------- 4. (선택) LLM 기준선·온톨로지 문장: reason_t6.py 의 이유 문장 추출을 같은 배정으로 조각화 ----------
    ex_p = os.path.join(d, "reason_extract.jsonl")
    llm_conds = []
    if os.path.exists(ex_p):
        rpar = read_json(os.path.join(d, "reason_params.json")) if os.path.exists(os.path.join(d, "reason_params.json")) else {}
        want = {c: c for c in LLM_CONDS}                                              # 기록의 cond → 표의 이름
        for c in ("O1", "O2-HB"):
            if f"{c}-문장" in rpar:                                                   # reason_t6 가 개발 구간에서 고른 k 의 문장
                want[f"{c}-문장@{rpar[c + '-문장']['value']}"] = f"{c}-문장"
        recs = [r for r in read_jsonl(ex_p) if r["cond"] in want and r["mention_id"] in Qh]
        ap_, cp_ = [], []
        for r in recs:                                                                # 문장 꼬리표는 질의 분야로 배정
            a2, c2 = recs_pairs([{"ext": {"stances": [dict(s, domain=Qh[r["mention_id"]]["domain"]) for s in r["ext"]["stances"]]}}])
            ap_ += a2
            cp_ += c2
        print(f"이유 문장 꼬리표 배정: 새로 배정 {asg.fill(ap_, cp_)}개")
        got = defaultdict(dict)
        for r in recs:
            dom = Qh[r["mention_id"]]["domain"]
            ps = []
            for s in r["ext"]["stances"]:
                for o in s.get("opinions") or []:
                    m = asg.a(dom, o.get("tag")) or {}
                    if not m.get("cat"):
                        continue
                    cs = o.get("consequence") or {}
                    cm = asg.c(cs.get("tag")) or {} if cs.get("tag") else {}
                    ps.append(piece(m["cat"], m.get("dir") or 1, SENT.get(o.get("sentiment"), 0), cm.get("cat"), cm.get("dir") or 0))
            got[want[r["cond"]]][r["mention_id"]] = ps
        for c in [x for x in list(want.values()) if x in got]:
            PR[c] = {i: got[c].get(i, []) for i in ids_h}                             # 문장이 없거나 조각이 없으면 빈 예측
            llm_conds.append(c)
        order += [c for c in dict.fromkeys(llm_conds)]

    # ---------- 5. 채점 ----------
    res = {c: {lv: micro([(PR[c][i], Gh[i]) for i in (ids_h if lv != "C" else [j for j in ids_h if pset(Gh[j], "C")])], lv)
               for lv, _ in LEVELS} for c in order}
    ref = a.ref if a.ref in order else ("O2-HB" if "O2-HB" in order else order[1])
    cq = {c: [counts(PR[c][i], Gh[i], MAIN) for i in ids_h] for c in order}           # 질의별 (맞힌·낸·정답) — 부트스트랩용
    err = {c: sum((errors(PR[c][i], Gh[i]) for i in ids_h), Counter()) for c in order}

    own_topics = defaultdict(list)                                                    # 본인 경험 단계 (eval_t6.py 와 같은 규칙)
    for b in boxes:
        own_topics[b["holder"]].append((b["topic"], b["kind"], b["domain"]))

    def level(q):
        own = own_topics[q["holder"]]
        if any(ts(q["topic"], t) >= P["tau_topic"] and dm == q["domain"] for t, _, dm in own):
            return "①"
        if any(ts(q["kind"], k) >= P["tau_kind"] and dm == q["domain"] for _, k, dm in own):
            return "②"
        return "③" if any(dm == q["domain"] for _, _, dm in own) else "④"
    lvl = {i: level(Qh[i]) for i in ids_h}

    def fmt(ps):
        return " | ".join(f"{aname.get(t['cat'], t['cat'])}{'+' if t['dir'] > 0 else '−'}·{({1: '긍정', 0: '중립', -1: '부정'})[t['sent']]}"
                          + (f"→{cname.get(t['C_cat'], t['C_cat'])}{'+' if t['C_dir'] > 0 else '−'}" if t["C_cat"] else "") for t in ps)

    nice = lambda c: f"{c} ({rname(chosen[c][0])}, ε {chosen[c][1]:g})" if c in chosen else c
    n_c_gold = sum(1 for i in ids_h if pset(Gh[i], "C"))
    L = ["# T6 의견 조각 평가 (ASQP 식) — 속성 범주 · 방향 · 감정 · 결과 범주", "",
         "- 틀: 의견 조각 하나 = (속성 범주, 방향 +/−, 감정 긍정/중립/부정, 결과 범주, 결과 방향). 칸이 모두 정답과 같을 때만 맞힘 (Zhang et al., 2021 의 정확히 일치 채점)",
         f"- 대상 질의: 정답 의견에 속성 범주가 있는 Holdout 질의 {len(ids_h)}/{len(Qh)} (개발 구간 {len(ids_d)}/{len(Qd)}) · 정답 조각 질의당 평균 "
         f"{np.mean([len(pset(Gh[i], MAIN)) for i in ids_h]):.2f}개 · 결과 범주가 있는 질의 {n_c_gold}",
         "- 정답은 LLM 추출 → 배정 (사람 확인 전)",
         "- 온톨로지: Layer 2 투표의 속성 범주를 π 순으로, 방향 = m 의 부호, 감정 = 방향 × β̂ 의 부호 (|·| < ε 이면 중립), 결과 = 그 범주 의견들의 결과 중 무게가 가장 큰 것",
         "- 몇 개를 낼지와 ε 는 조건마다 개발 구간 ③ 수준 micro-F1 로 고름" + ("" if ids_d else " (개발 구간이 없어 상위 2개·ε 0 으로 미리 정함)"),
         "- micro-F1 = 2 × 맞힌 조각 수 / (낸 조각 수 + 정답 조각 수), 모든 질의를 모아 셈. ⑤ 결과만 수준은 정답에 결과가 있는 질의만", "",
         "## 수준별 micro-F1 (Holdout)", "",
         "| 조건 | " + " | ".join(n for _, n in LEVELS) + f" | ③ 정밀도 | ③ 재현율 | ③ 질의별 F1 | 낸 조각 수 | {ref} − 이 조건 (③ micro-F1, 95% 구간) |",
         "|---|" + "---|" * (len(LEVELS) + 5)]
    for c in order:
        s = res[c]
        bt = "" if c == ref else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot_micro(cq[ref], cq[c]))
        L.append(f"| {nice(c)} | " + " | ".join(f"{s[lv]['f1']:.3f}" if s[lv]["n"] else "–" for lv, _ in LEVELS)   # 정답에 결과가 없으면 ⑤ 는 –
                 + f" | {s[MAIN]['p']:.3f} | {s[MAIN]['r']:.3f} | {s[MAIN]['macro']:.3f} | {s[MAIN]['n_pred']:.2f} | {bt} |")
    L += ["", "## 어디서 틀렸나 (③ 수준 정답 조각 기준, Holdout)", "",
          "| 조건 | 정답 조각 | 맞음 | 속성 범주 못 냄 | 범주는 맞고 방향 다름 | 방향까지 맞고 감정 다름 |", "|---|---|---|---|---|---|"]
    for c in order:
        e = err[c]
        tot = sum(e.values()) or 1
        L.append(f"| {c} | {tot} | " + " | ".join(f"{e[k]} ({e[k] / tot:.0%})" for k in ["맞음", "범주 못 냄", "방향 다름", "감정 다름"]) + " |")
    L += ["", "## 본인 경험 단계별 ③ micro-F1", "",
          "① 같은 대상을 말해 봄 · ② 같은 종류만 · ③ 같은 분야의 다른 물건만 · ④ 그 분야를 말한 적 없음", "",
          "| 조건 | " + " | ".join(f"{v} (n {sum(lvl[i] == v for i in ids_h)})" for v in "①②③④") + " |", "|---|---|---|---|---|"]
    for c in order:
        L.append(f"| {c} | " + " | ".join(
            f"{micro([(PR[c][i], Gh[i]) for i in ids_h if lvl[i] == v], MAIN)['f1']:.3f}" if any(lvl[i] == v for i in ids_h) else "–" for v in "①②③④") + " |")
    byp = sorted({Qh[i]["holder"] for i in ids_h})
    L += ["", "## 사람별 ③ micro-F1", "", "| 조건 | " + " | ".join(byp) + " |", "|---|" + "---|" * len(byp)]
    for c in order:
        L.append(f"| {c} | " + " | ".join(
            f"{micro([(PR[c][i], Gh[i]) for i in ids_h if Qh[i]['holder'] == p], MAIN)['f1']:.3f} (n {sum(Qh[i]['holder'] == p for i in ids_h)})" for p in byp) + " |")
    L += ["", "## 개발 구간 — 규칙별 ③ micro-F1 (고르기용, 조건마다 상위 5개)", "", "| 조건 | 규칙 | ε | micro-F1 | 정밀도 | 재현율 | 낸 조각 수 |", "|---|---|---|---|---|---|---|"]
    for c in [x for x in order if x in chosen]:
        rows_c = sorted([x for x in dev_tab if x[0] == c], key=lambda x: -x[3]["f1"])[:5]
        for _, r, e, s in rows_c:
            mark = " ← 고름" if (r, e) == tuple(chosen[c]) else ""
            L.append(f"| {c} | {rname(r)}{mark} | {e:g} | {s['f1']:.3f} | {s['p']:.3f} | {s['r']:.3f} | {s['n_pred']:.2f} |")
    L += ["", "한계: ASQP 의 측면어·의견어(원문 구절) 칸은 비교하지 않는다 (트윈은 사전의 범주로만 답함). 정답과 LLM 문장의 조각 모두 LLM 추출·배정이라 사람 확인 전. "
          "결과 범주가 붙은 정답이 적으면 ④·⑤ 수준은 참고로만 본다. 찬반은 eval_t6.md, 이유 범주 집합은 reason_t6.md."]
    open(os.path.join(d, "aspect_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    write_csv(os.path.join(d, "aspect_t6_rows.csv"),
              ["질의 ID", "사람", "대상", "종류", "분야", "경험 단계", "정답 찬반", "정답 조각"] + [f"{c} 조각" for c in order] + [f"{c} ③ F1" for c in order],
              [[i, Qh[i]["holder"], Qh[i]["topic"], Qh[i]["kind"], Qh[i]["domain"], lvl[i], Qh[i]["gold"], fmt(Gh[i])]
               + [fmt(PR[c][i]) for c in order]
               + [round(2 * x[0] / (x[1] + x[2]), 3) if x[1] + x[2] else "" for x in (counts(PR[c][i], Gh[i], MAIN) for c in order)] for i in ids_h])
    print("\n".join(L[:12 + len(order)]))
    print(f"→ {os.path.join(d, 'aspect_t6.md')}")


if __name__ == "__main__":
    main()
