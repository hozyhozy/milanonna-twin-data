#!/usr/bin/env python3
"""T6 부정 기여 가중 (12/08 cc62) — U = Σ π·m·β̂ 에서 '싫은 쪽' 기여에 무게를 더 준다. Dev 에서 고르고 Holdout 에서 채점.

.venv-st/bin/python experiments/fittwin/neg_weight_t6.py --run cc62
  (먼저 llm_m_t6.py 를 Dev·Holdout 로 돌려 llm_m_terms.json · llm_m_terms_holdout.json 을 만든다)

왜
  가중 평균이라 '비싸다'(싫음) 하나가 '양 많음·맛 진함'(좋음) 여럿에 묻힌다 (예: C28 · 파이브 가이즈, m_LLM 가격대 +0.8 로
  위치는 맞았는데 U = +0.10 → 지지). 부정 정보가 판단에 더 크게 작용한다는 연구(손실 회피 Kahneman & Tversky;
  속성 성과의 비대칭 영향 Mittal, Ross & Baldasare 1998)와 비보상 규칙(접속 규칙·측면 제거 Tversky 1972)을 옮긴다.
  부정은 m 이 아니라 기여 t = π·m·β̂ < 0 (이 사람이 싫어하는 쪽에 대상이 있음) 을 뜻한다.

규칙 (기본 바탕 = O3+LLMm+δ개인, 비교용으로 O3 바탕에도 같은 규칙)
  ASYM(λ) : U = Σ t·(λ if t < 0 else 1)          λ = 1 이면 바탕 그대로. 손실 회피 꼴.
  VETO(τ) : 어떤 속성이든 t ≤ −τ 면 거절, 아니면 U 를 θ 로 자름.   접속(비보상) 규칙 꼴.
  λ·τ 와 θ 는 Dev 에서 함께 고른다 (Dev 전체에서 macro-F1 최대). Dev 정직 비교는 반반 교차(20번 × 2).
  Holdout 은 Dev 에서 고른 값으로 고정 — Holdout 으로 고르지 않는다.

출력 (run 폴더): neg_weight_t6.md
"""
import argparse, csv, glob, json, os, random, sys
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, STANCES  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402

THETAS = [round(x / 100, 2) for x in range(0, 41)] + [round(x / 100, 2) for x in range(42, 61, 2)]
LAMBDAS = [1, 1.25, 1.5, 2, 2.5, 3, 4, 6]
TAUS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
LAB = {s: i for i, s in enumerate(STANCES)}                                        # 지지/조건부/거절 → 0/1/2


def mf1(pred, gold):
    """macro-F1 (세 입장, 빠른 계산). pred·gold: 정수 배열."""
    f = []
    for k in range(3):
        tp = np.sum((pred == k) & (gold == k))
        pp = np.sum(pred == k)
        gp = np.sum(gold == k)
        p = tp / pp if pp else 0.0
        r = tp / gp if gp else 0.0
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f))


def scores(terms, rule, a):
    """질의마다 (U, 가장 나쁜 기여). rule: asym / veto. a: λ (asym) 또는 무시 (veto)."""
    U, worst = [], []
    for ts in terms:
        t = np.array([w * m * b for _, w, m, b in ts]) if ts else np.zeros(1)
        if rule == "asym":
            U.append(float(np.sum(np.where(t < 0, a * t, t))))
        else:
            U.append(float(np.sum(t)))
        worst.append(float(np.min(t)))
    return np.array(U), np.array(worst)


def decide(U, worst, th, tau=None):
    p = np.where(U >= th, LAB["지지"], np.where(U <= -th, LAB["거절"], LAB["조건부"]))
    if tau is not None:
        p = np.where(worst <= -tau, LAB["거절"], p)
    return p


def grid(rule, terms, gold, idx=None):
    """→ [(macro-F1, 매개변수, θ)] 전체 격자. idx: 쓸 질의 위치."""
    out = []
    params = LAMBDAS if rule == "asym" else TAUS
    for a in params:
        U, worst = scores(terms, rule, a)
        if idx is not None:
            U, worst, g = U[idx], worst[idx], gold[idx]
        else:
            g = gold
        for th in THETAS:
            p = decide(U, worst, th, a if rule == "veto" else None)
            out.append((mf1(p, g), a, th))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    d = run_dir(a.run)
    dv = read_json(os.path.join(d, "llm_m_terms.json"))
    ho = read_json(os.path.join(d, "llm_m_terms_holdout.json"))
    BASES = ["O3+LLMm+δ개인", "O3"]

    # ---- Dev: 고르기 ----
    dids = sorted(dv["gold"])
    dgold = np.array([LAB[dv["gold"][i]] for i in dids])
    chosen, L = {}, ["# T6 부정 기여 가중 — Dev 에서 고르고 Holdout 에서 채점 (cc62)", "",
                     "기여 t = π·m·β̂. 부정 = t < 0 (이 사람이 싫어하는 쪽에 대상이 있음). θ 와 λ·τ 는 Dev 에서만 고름.", "",
                     "## Dev — 규칙별 최적 (Dev 전체에서 고름 · 같은 Dev 로 채점 — 낙관적)", "",
                     "| 바탕 | 규칙 | 매개변수 | θ | macro-F1 | 거절 재현 | 거절 예측 수 |", "|---|---|---|---|---|---|---|"]
    curve = []
    for base in BASES:
        terms = [dv["terms"][base].get(i, []) for i in dids]
        for rule in ("base", "asym", "veto"):
            if rule == "base":
                g = [x for x in grid("asym", terms, dgold) if x[1] == 1]
            else:
                g = grid(rule, terms, dgold)
            best = max(g, key=lambda x: (x[0], -x[2]))
            chosen[(base, rule)] = best[1:]
            U, worst = scores(terms, "asym" if rule != "veto" else "veto", best[1] if rule != "veto" else 1)
            p = decide(U, worst, best[2], best[1] if rule == "veto" else None)
            rc = np.sum((p == 2) & (dgold == 2)) / np.sum(dgold == 2)
            pname = "—" if rule == "base" else (f"λ {best[1]}" if rule == "asym" else f"τ {best[1]}")
            L.append(f"| {base} | {rule.upper()} | {pname} | {best[2]:.2f} | {best[0]:.3f} | {rc:.3f} | {int(np.sum(p == 2))} |")
            if rule == "asym":
                for lam in LAMBDAS:
                    gb = max([x for x in g if x[1] == lam], key=lambda x: x[0])
                    curve.append((base, lam, gb[2], gb[0]))
    L += ["", "## Dev — λ 마다 가장 좋은 θ 와 macro-F1 (ASYM)", "", "| 바탕 | λ | θ | macro-F1 |", "|---|---|---|---|"]
    L += [f"| {b} | {lam} | {th:.2f} | {mf:.3f} |" for b, lam, th, mf in curve]

    # Dev 정직 비교: 반에서 고르고 나머지 반에서 채점
    L += ["", "## Dev — 반에서 고르고 나머지 반에서 채점 (무작위 반 나누기 20번 × 2)", "",
          "| 바탕 | 규칙 | macro-F1 평균 | − 같은 바탕 BASE (높은 비율) | 거절 재현 평균 |", "|---|---|---|---|---|"]
    n = len(dids)
    for base in BASES:
        terms = [dv["terms"][base].get(i, []) for i in dids]
        res = {r: [] for r in ("base", "asym", "veto")}
        for rep in range(20):
            sh = list(range(n))
            random.Random(rep).shuffle(sh)
            halves = [np.array(sh[:n // 2]), np.array(sh[n // 2:])]
            for k in (0, 1):
                tr, te = halves[k], halves[1 - k]
                for rule in res:
                    g = grid("asym" if rule == "base" else rule, terms, dgold, tr)
                    if rule == "base":
                        g = [x for x in g if x[1] == 1]
                    _, pa, th = max(g, key=lambda x: (x[0], -x[2]))
                    U, worst = scores(terms, "veto" if rule == "veto" else "asym", pa if rule != "veto" else 1)
                    p = decide(U[te], worst[te], th, pa if rule == "veto" else None)
                    res[rule].append((mf1(p, dgold[te]), np.sum((p == 2) & (dgold[te] == 2)) / max(1, np.sum(dgold[te] == 2))))
        b0 = np.array([x[0] for x in res["base"]])
        for rule, v in res.items():
            m = np.array([x[0] for x in v])
            dd = m - b0
            L.append(f"| {base} | {rule.upper()} | {m.mean():.3f} | {'' if rule == 'base' else f'{dd.mean():+.3f} ({(dd > 0).mean():.0%})'} | "
                     f"{np.mean([x[1] for x in v]):.3f} |")

    # ---- Holdout: Dev 에서 고른 값으로 ----
    rows_csv = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows_csv}
    stage = {r["질의 ID"]: r["본인 경험 단계"] for r in rows_csv}
    iq = json.load(open(os.path.join(d, "commonsense", "item_queries.json"), encoding="utf-8"))
    cs = {}
    for f in sorted(glob.glob(os.path.join(d, "commonsense", "S_*.out.jsonl"))):
        for x in read_jsonl(f):
            for q in iq[str(x["i"])]:
                cs[q] = x["clarity"]
    preds = {}
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        preds.setdefault(x["cond"], []).append(x)
    o3l = os.path.join(d, "predictions_t6_o3llm.jsonl")
    if os.path.exists(o3l):
        preds["O3→LLM"] = read_jsonl(o3l)
    hids = [i for i in sorted(gold) if i in ho["terms"]["O3"] or i in ho["terms"]["O3+LLMm+δ개인"]]
    hids = sorted(gold)
    names = {}
    for base in BASES:
        terms = [ho["terms"][base].get(i, []) for i in hids]
        for rule in ("base", "asym", "veto"):
            pa, th = chosen[(base, rule)]
            U, worst = scores(terms, "veto" if rule == "veto" else "asym", pa if rule != "veto" else 1)
            p = decide(U, worst, th, pa if rule == "veto" else None)
            tag = "" if rule == "base" else (f" ASYM λ{pa}" if rule == "asym" else f" VETO τ{pa}")
            nm = f"{base}{tag} θ{th:.2f}"
            names[(base, rule)] = nm
            preds[nm] = [{"mention_id": i, "pred": STANCES[k], "confidence": "답"} for i, k in zip(hids, p)]
    BASE = names[("O3+LLMm+δ개인", "base")]
    NEWS = [names[("O3+LLMm+δ개인", "asym")], names[("O3+LLMm+δ개인", "veto")]]
    order = ["B0-인구", "B1-RAG+분포", "O3→LLM", names[("O3", "base")], names[("O3", "asym")], names[("O3", "veto")], BASE] + NEWS
    REFS = [BASE, "B1-RAG+분포", "O3→LLM"]

    def table(ids, title):
        ids = set(ids)
        gd = Counter(gold[q] for q in ids)
        T = ["", f"### {title} — 질의 {len(ids)}개 (정답 지지/조건부/거절 {gd['지지']}/{gd['조건부']}/{gd['거절']})", "",
             "| 조건 | n | macro-F1 | 정확도 | 거절 재현 (맞힘/예측) | 거절 정밀도 | " + " | ".join(f"ASYM − {r.split(' θ')[0]}" for r in REFS) + " | " +
             " | ".join(f"VETO − {r.split(' θ')[0]}" for r in REFS) + " |", "|" + "---|" * (6 + 2 * len(REFS))]
        for c in order:
            rs = [x for x in preds.get(c, []) if x["mention_id"] in ids]
            if not rs:
                continue
            sm = summarize(rs, gold)
            tp = sum(x["pred"] == "거절" and gold[x["mention_id"]] == "거절" for x in rs)
            pp = sum(x["pred"] == "거절" for x in rs)
            gp = sum(gold[x["mention_id"]] == "거절" for x in rs)
            cells = []
            for nw in NEWS:
                new = [x for x in preds[nw] if x["mention_id"] in ids]
                for r in REFS:
                    if c != r:
                        cells.append("")
                        continue
                    bs = paired_bootstrap(new, rs, gold)
                    cells.append(f"{bs[0]:+.3f} [{bs[1]:+.3f}, {bs[2]:+.3f}]" if bs else "")
            T.append(f"| {c} | {len(rs)} | {sm['macro_f1_all']:.3f} | {sm['acc_all']:.3f} | {tp / gp if gp else 0:.3f} ({tp}/{pp}) | "
                     f"{tp / pp if pp else 0:.2f} | " + " | ".join(cells) + " |")
        return T

    asked = {x["mention_id"] for x in preds.get("B1-RAG+분포", [])}
    weak = {q for q, v in cs.items() if v != "뚜렷"}
    clear = {q for q, v in cs.items() if v == "뚜렷"}
    s4 = {q for q in gold if stage.get(q) == "④"}
    L += ["", "## Holdout — Dev 에서 고른 값 고정", "",
          "붓스트랩 2,000번 seed 0 (같은 질의끼리). B1-RAG+분포 · O3→LLM 은 688 질의만 물었다.",
          "m_LLM 은 Claude 서브에이전트가 매긴 값 (사람 검수 없음). B1 · O3→LLM 도 Claude 계열."]
    L += table(gold, "전체")
    L += table(asked, "B1 · O3→LLM 을 물은 질의")
    L += table(clear & asked, "상식 뚜렷 × 물은 질의")
    L += table(weak & asked, "상식 약함·없음 × 물은 질의")
    L += table(s4 & weak, "④ 그 분야를 말한 적 없음 × 상식 약함·없음")
    # 예: C28 · 파이브 가이즈
    q = "HQ-01694"
    if q in gold:
        L += ["", f"### 예: {q} (정답 {gold[q]})", ""]
        for c in order:
            x = next((y for y in preds.get(c, []) if y["mention_id"] == q), None)
            if x:
                L.append(f"- {c}: {x['pred']}")
    open(os.path.join(d, "neg_weight_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
