#!/usr/bin/env python3
"""T6 사람별 결정 속성 (12/08 cc62) — 이 사람에게 어떤 속성이 입장을 '결정'하는지 Train 에서 재고, 그 속성의 기여에 무게를 더 준다.

.venv-st/bin/python experiments/fittwin/decisive_t6.py --run cc62
  (먼저 llm_m_t6.py 를 Dev·Holdout 로 돌려 llm_m_terms.json · llm_m_terms_holdout.json 을 만든다)

왜
  부정 가중을 모두에게 똑같이 걸면 효과가 없었다 (neg_weight_t6.py). C28 · 파이브 가이즈처럼 '가격 하나로 거절'하는 사람이 있고,
  단점을 말해도 결국 찬성하는 사람도 있다. 그래서 '이 사람이 이 속성을 나쁘게 말하면 실제로 거절까지 가나'를 사람별로 잰다.

결정성 (Train 상자 · 사람 × 속성 · HB 로 추정, hb_taste.fit_taste 와 같은 모형)
  상자 = 한 입장(찬성/조건부/반대, score +1/0/−1)과 그 안의 속성 의견(감성 +1/−1, 0 은 뺌).
  v (부정 결정성) : 감성 −1 인 의견마다 y = −score  (반대 +1 · 조건부 0 · 찬성 −1). 나쁘게 말하면 거절까지 가나.
  p (긍정 결정성) : 감성 +1 인 의견마다 y = +score  (찬성 +1 · 조건부 0 · 반대 −1). 좋게 말하면 지지까지 가나.
  HB: y ~ N(μ_f + σ_f·z[사람], σ_e). 의견이 없는 사람·속성은 μ_f (그 속성의 모두 평균).

규칙 (바탕 = O3+LLMm+δ개인 의 질의별 기여 t_f = π_f·m_f·β̂_f)
  g_f = exp(γ · d_f),  d_f = v_P(f) if t_f < 0 else p_P(f)
  U = Σ t_f·g_f / Σ π_f·g_f × Σ π_f       (π 를 g 로 다시 매긴 가중 평균, 전체 질량은 그대로)
  DEC개인 : d = 사람별 추정 (본인 의견이 없으면 μ_f)
  DEC공통 : d = μ_f 만 (사람 정보 없음 — '모두에게 결정적인 속성')      ← 사람별인지 가르는 비교
  -부정  : 부정 기여에만 g = exp(γ·v), 긍정 기여는 g = 1 (p 는 모든 속성에서 0.8–1.0 로 거의 같아 정보가 적음)
  γ·θ 는 Dev 에서만 고르고 Holdout 은 고정. γ = 0 이면 바탕 그대로.

출력 (run 폴더): decisive_t6.md · decisive_t6.json (속성별 μ_f·σ_f, 사람별 v·p)
"""
import argparse, csv, glob, json, os, random, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, STANCES  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402
from neg_weight_t6 import mf1, THETAS, LAB  # noqa: E402

GAMMAS = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
BASE = "O3+LLMm+δ개인"


def fit_decisive(boxes, hbo):
    from hb_taste import fit_taste
    neg, pos = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for b in boxes:
        if b.get("score") is None or b.get("split", "Train") != "Train":
            continue
        for o in b.get("opinions") or []:
            if not (o.get("cat") and o.get("dir") in (1, -1)):
                continue
            if o["sentiment"] == -1:
                neg[b["holder"]][o["cat"]].append(-b["score"])
            elif o["sentiment"] == 1:
                pos[b["holder"]][o["cat"]].append(b["score"])
    out = {}
    for name, ev in (("v", neg), ("p", pos)):
        ev = {p: {f: list(x) for f, x in fs.items()} for p, fs in ev.items()}
        out[name] = (fit_taste(ev, **hbo), ev)
    return out


def dval(R, p, f, personal):
    r, _ = R
    if personal and r["n"].get((p, f)):
        return r["beta"][(p, f)]
    return r["mu"].get(f, 0.0)


def scores(terms, persons, D, gamma, personal, negonly=False):
    U = []
    for ts, p in zip(terms, persons):
        if not ts:
            U.append(0.0)
            continue
        num = den = tot = 0.0
        for f, w, m, b in ts:
            t = w * m * b
            if negonly and t >= 0:                                                 # 부정만: 긍정 기여는 무게 1
                g = 1.0
            else:
                dd = dval(D["v"] if t < 0 else D["p"], p, f, personal)
                g = float(np.exp(gamma * dd))
            num += t * g
            den += w * g
            tot += w
        U.append(num / den * tot if den > 0 else 0.0)
    return np.array(U)


def decide(U, th):
    return np.where(U >= th, LAB["지지"], np.where(U <= -th, LAB["거절"], LAB["조건부"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    a = ap.parse_args()
    d = run_dir(a.run)
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    info, dom_of = {}, {}
    for dom, v in cb["domains"].items():
        for c in (v["categories"] if isinstance(v, dict) else v):
            info[c["id"]], dom_of[c["id"]] = c, dom
    D = fit_decisive(boxes, hbo)

    # ---- 결정성 표 ----
    L = ["# T6 사람별 결정 속성 — Dev 에서 고르고 Holdout 에서 채점 (cc62)", "",
         "v = 그 속성을 나쁘게 말했을 때 실제로 거절까지 가는 정도 (반대 +1 · 조건부 0 · 찬성 −1 의 평균, HB).",
         "p = 좋게 말했을 때 지지까지 가는 정도. μ_f = 모두 평균, σ_f = 사람마다 퍼짐 (클수록 '사람별'로 다름).", ""]
    for name, title in (("v", "부정 결정성 v"), ("p", "긍정 결정성 p")):
        r, ev = D[name]
        nf, pf = Counter(), Counter()
        for p, fs in ev.items():
            for f, x in fs.items():
                nf[f] += len(x)
                pf[f] += 1
        L += [f"## {title} — 의견 15개 이상인 속성, μ_f 큰 순 (σ_e {r['sig_e']:.2f} · R̂ 최대 {r.get('rhat_max', float('nan')):.3f} · 발산 {r.get('divergences')})", "",
              "| 분야 | 속성 | 의견 수 | 사람 수 | μ_f | σ_f | κ_f |", "|---|---|---|---|---|---|---|"]
        for f in sorted([f for f in r["mu"] if nf[f] >= 15], key=lambda f: -r["mu"][f]):
            L.append(f"| {dom_of.get(f, '')} | {info.get(f, {}).get('name', f)} | {nf[f]} | {pf[f]} | {r['mu'][f]:+.2f} | {r['sigma'][f]:.2f} | {r['kappa'][f]:.1f} |")
        L.append("")
    # 사람별로 공통보다 뚜렷이 '결정적'인 부정 속성 (본인 의견 3개 이상)
    r, ev = D["v"]
    sp = []
    for (p, f), bval in r["beta"].items():
        n = r["n"].get((p, f), 0)
        if n >= 3:
            sp.append((bval - r["mu"][f], p, f, bval, n))
    sp.sort(reverse=True)
    L += ["## 사람별 부정 결정성이 모두 평균보다 높은 예 (본인 부정 의견 3개 이상, 상위 15)", "",
          "| 사람 | 분야 | 속성 | 본인 부정 의견 | v (본인) | μ_f (모두) |", "|---|---|---|---|---|---|"]
    for diff, p, f, bval, n in sp[:15]:
        L.append(f"| {p} | {dom_of.get(f, '')} | {info.get(f, {}).get('name', f)} | {n} | {bval:+.2f} | {r['mu'][f]:+.2f} |")
    L += ["", "## 반대로 낮은 예 (단점을 말해도 결국 찬성 쪽 · 하위 10)", "",
          "| 사람 | 분야 | 속성 | 본인 부정 의견 | v (본인) | μ_f (모두) |", "|---|---|---|---|---|---|"]
    for diff, p, f, bval, n in sp[-10:][::-1]:
        L.append(f"| {p} | {dom_of.get(f, '')} | {info.get(f, {}).get('name', f)} | {n} | {bval:+.2f} | {r['mu'][f]:+.2f} |")
    json.dump({k: {"mu": D[k][0]["mu"], "sigma": D[k][0]["sigma"],
                   "person": [{"person": p, "cat": f, "value": round(v, 4), "n": D[k][0]["n"].get((p, f), 0)}
                              for (p, f), v in sorted(D[k][0]["beta"].items()) if D[k][0]["n"].get((p, f))]} for k in D},
              open(os.path.join(d, "decisive_t6.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)

    # ---- Dev: γ·θ 고르기 ----
    dv = read_json(os.path.join(d, "llm_m_terms.json"))
    ho = read_json(os.path.join(d, "llm_m_terms_holdout.json"))
    dids = sorted(dv["gold"])
    dgold = np.array([LAB[dv["gold"][i]] for i in dids])
    dterms = [dv["terms"][BASE].get(i, []) for i in dids]
    dpers = [dv["person"][i] for i in dids]
    RULES = {"BASE": (True, False), "DEC개인": (True, False), "DEC공통": (False, False),       # (사람별?, 부정만?)
             "DEC개인-부정": (True, True), "DEC공통-부정": (False, True)}
    Ucache = {}
    for rule, (personal, negonly) in RULES.items():
        for g in ([0] if rule == "BASE" else GAMMAS):
            Ucache[(rule, g)] = scores(dterms, dpers, D, g, personal, negonly)

    def best_of(rule, idx=None):
        cands = []
        for g in ([0] if rule == "BASE" else GAMMAS):
            U = Ucache[(rule, g)]
            Ui, gi = (U, dgold) if idx is None else (U[idx], dgold[idx])
            for th in THETAS:
                cands.append((mf1(decide(Ui, th), gi), g, th))
        return max(cands, key=lambda x: (x[0], -x[1], -x[2]))
    chosen = {}
    L += ["", "## Dev — 규칙별 최적 (Dev 전체에서 고름 · 같은 Dev 로 채점 — 낙관적)", "",
          "| 규칙 | γ | θ | macro-F1 | 거절 재현 | 거절 예측 수 |", "|---|---|---|---|---|---|"]
    for rule in RULES:
        mf, g, th = best_of(rule)
        chosen[rule] = (g, th)
        p = decide(Ucache[(rule, g)], th)
        L.append(f"| {rule} | {g} | {th:.2f} | {mf:.3f} | {np.sum((p == 2) & (dgold == 2)) / np.sum(dgold == 2):.3f} | {int(np.sum(p == 2))} |")
    RR = [r for r in RULES if r != "BASE"]
    L += ["", "## Dev — γ 마다 가장 좋은 θ 의 macro-F1", "", "| γ | " + " | ".join(RR) + " |", "|---|" + "---|" * len(RR)]
    for g in GAMMAS:
        row = [max(mf1(decide(Ucache[(rule, g)], th), dgold) for th in THETAS) for rule in RR]
        L.append(f"| {g} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    n = len(dids)
    res = {r: [] for r in RULES}
    for rep in range(20):
        sh = list(range(n))
        random.Random(rep).shuffle(sh)
        halves = [np.array(sh[:n // 2]), np.array(sh[n // 2:])]
        for k in (0, 1):
            tr, te = halves[k], halves[1 - k]
            for rule in RULES:
                _, g, th = best_of(rule, tr)
                p = decide(Ucache[(rule, g)][te], th)
                res[rule].append((mf1(p, dgold[te]), np.sum((p == 2) & (dgold[te] == 2)) / max(1, np.sum(dgold[te] == 2))))
    L += ["", "## Dev — 반에서 고르고 나머지 반에서 채점 (무작위 반 나누기 20번 × 2)", "",
          "| 규칙 | macro-F1 평균 | − BASE (높은 비율) | 개인 − 같은 꼴 공통 (높은 비율) | 거절 재현 평균 |", "|---|---|---|---|---|"]
    b0 = np.array([x[0] for x in res["BASE"]])
    for rule, v in res.items():
        m = np.array([x[0] for x in v])
        dB = m - b0
        pc = ""
        if "개인" in rule:
            dC = m - np.array([x[0] for x in res[rule.replace("개인", "공통")]])
            pc = f"{dC.mean():+.3f} ({(dC > 0).mean():.0%})"
        L.append(f"| {rule} | {m.mean():.3f} | {'' if rule == 'BASE' else f'{dB.mean():+.3f} ({(dB > 0).mean():.0%})'} | {pc} | "
                 f"{np.mean([x[1] for x in v]):.3f} |")

    # ---- Holdout ----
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
    for x in read_jsonl(os.path.join(d, "predictions_t6.jsonl")):
        if x["cond"] == "O3":
            preds.setdefault("O3", []).append(x)
    hids = sorted(gold)
    hterms = [ho["terms"][BASE].get(i, []) for i in hids]
    hpers = [ho["person"].get(i) for i in hids]
    names = {}
    for rule, (personal, negonly) in RULES.items():
        g, th = chosen[rule]
        p = decide(scores(hterms, hpers, D, g, personal, negonly), th)
        nm = f"{BASE} {rule} γ{g} θ{th:.2f}" if rule != "BASE" else f"{BASE} θ{th:.2f}"
        names[rule] = nm
        preds[nm] = [{"mention_id": i, "pred": STANCES[k], "confidence": "답"} for i, k in zip(hids, p)]
    NEW = names["DEC개인-부정"]
    order = ["B0-인구", "B1-RAG+분포", "O3→LLM", "O3", names["BASE"], names["DEC공통"], names["DEC개인"], names["DEC공통-부정"], NEW]
    REFS = [names["BASE"], names["DEC공통-부정"], "B1-RAG+분포", "O3→LLM"]
    short = {names["BASE"]: "바탕", names["DEC공통-부정"]: "DEC공통-부정", "B1-RAG+분포": "B1", "O3→LLM": "O3→LLM"}

    def table(ids, title):
        ids = set(ids)
        gd = Counter(gold[q] for q in ids)
        T = ["", f"### {title} — 질의 {len(ids)}개 (정답 지지/조건부/거절 {gd['지지']}/{gd['조건부']}/{gd['거절']})", "",
             "| 조건 | n | macro-F1 | 정확도 | 거절 재현 (맞힘/예측) | 거절 정밀도 | " + " | ".join(f"DEC개인-부정 − {short[r]}" for r in REFS) + " |",
             "|" + "---|" * (6 + len(REFS))]
        new = [x for x in preds[NEW] if x["mention_id"] in ids]
        for c in order:
            rs = [x for x in preds.get(c, []) if x["mention_id"] in ids]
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
            T.append(f"| {c} | {len(rs)} | {sm['macro_f1_all']:.3f} | {sm['acc_all']:.3f} | {tp / gp if gp else 0:.3f} ({tp}/{pp}) | "
                     f"{tp / pp if pp else 0:.2f} | " + " | ".join(cells) + " |")
        return T

    asked = {x["mention_id"] for x in preds.get("B1-RAG+분포", [])}
    weak = {q for q, v in cs.items() if v != "뚜렷"}
    clear = {q for q, v in cs.items() if v == "뚜렷"}
    s4 = {q for q in gold if stage.get(q) == "④"}
    L += ["", "## Holdout — Dev 에서 고른 γ·θ 고정", "",
          "붓스트랩 2,000번 seed 0 (같은 질의끼리). B1-RAG+분포 · O3→LLM 은 688 질의만 물었다. m_LLM 은 Claude 서브에이전트 값 (사람 검수 없음)."]
    L += table(gold, "전체")
    L += table(asked, "B1 · O3→LLM 을 물은 질의")
    L += table(clear & asked, "상식 뚜렷 × 물은 질의")
    L += table(weak & asked, "상식 약함·없음 × 물은 질의")
    L += table(s4 & weak, "④ 그 분야를 말한 적 없음 × 상식 약함·없음")
    q = "HQ-01694"
    if q in gold:
        L += ["", f"### 예: {q} (정답 {gold[q]})", ""]
        for c in order:
            x = next((y for y in preds.get(c, []) if y["mention_id"] == q), None)
            if x:
                L.append(f"- {c}: {x['pred']}")
        p = ho["person"][q]
        L.append(f"- {p} 의 가격대(D04-08) 부정 결정성: 본인 의견 {D['v'][0]['n'].get((p, 'D04-08'), 0)}개 · "
                 f"v = {dval(D['v'], p, 'D04-08', True):+.2f} (μ_f {D['v'][0]['mu'].get('D04-08', 0):+.2f})")
    open(os.path.join(d, "decisive_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
