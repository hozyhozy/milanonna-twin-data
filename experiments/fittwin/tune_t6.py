#!/usr/bin/env python3
"""T6 개발 구간 조정 (중간 발표판) — 개발 구간(2024-07 ~ 12) 입장으로 입장 임계값 θ 를 고른다. Holdout 은 보지 않는다 (MR7).

.venv-st/bin/python experiments/fittwin/extract_stances.py --run mid_yt --data <개발 구간 자료> --split Dev --persons P01,P02
.venv-st/bin/python experiments/fittwin/tune_t6.py --run mid_yt --persons P01,P02
.venv-st/bin/python experiments/fittwin/eval_t6.py --run mid_yt --persons P01,P02      # params_t6.json 의 θ 로 Holdout 한 번 채점

θ 는 U(취향 점수)를 입장으로 자르는 문턱뿐이라 (U ≥ θ 지지, U ≤ −θ 거절, 그 사이 조건부)
개발 구간 질의마다 U 를 한 번 계산하고 θ 후보마다 다시 자른다.
고르는 기준: 조건마다 개발 구간 macro-F1 최대 (같으면 기본값 0.25 에 가까운 쪽). 조정하지 않은 다른 조건은 O2-HB 의 θ.
조건마다 따로 고르는 이유: 제안 방식만 개발 구간으로 손보면 비교가 기울어짐 (기준선 B1-RAG 도 개발 구간에서 설정을 고름).

출력 (run 폴더)
  params_t6.json          {"theta": …} — eval_t6.py 가 읽음
  tune_t6.md              θ 후보별 개발 구간 macro-F1 · 정확도 · 예측 분포
  tune_t6_rows.csv        개발 구간 질의·정답 (baselines_t6.py --split Dev 가 같은 질의로 기준선 설정을 고를 때 씀)
  predictions_t6_dev.jsonl  고른 θ 의 MAJ · O1 · O2-HB · O2-HB-all 예측
  tune_t6_cveps.md        (--cveps-grid 를 줄 때) O3 Layer 1 요소별 하한 ε 후보별 개발 구간 macro-F1 — 보고만 하고 바꾸지 않음.
                          고른 ε 는 ftcommon.T6_PARAMS["cv_eps"] 에 적는다 (12/06)
  tune_t6_aceps.md        (--aceps-grid 를 줄 때) O3 Layer 2 관련도 하한 ε_AC 후보별 — 같은 방식. 고른 값은 T6_PARAMS["ac_eps"]

ε 후보 보기:  .venv-st/bin/python experiments/fittwin/tune_t6.py --run mid_yt --persons P01,P02 --cveps-grid 0,0.01,0.05,0.1,0.2,0.3
ε_AC 후보:    ... --aceps-grid 0,0.05,0.1,0.2,0.3,0.5
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from ftcommon import run_dir, read_json, write_jsonl, write_csv, T6_PARAMS, STANCES
from graph import load_maps
from infer_t6 import TextSim, majority, make_twins, V3_CONDS, TwinV3
from eval_t6 import make_queries
from metrics import summarize

CONDS = ["O1", "O2-HB", "O2-HB-all"] + V3_CONDS                              # v3 조건도 각자 θ 를 고른다 (12/04)


def cut(U, th):
    return "지지" if U >= th else "거절" if U <= -th else "조건부"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--persons", default="")
    ap.add_argument("--grid", default="0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6", help="θ 후보")
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--cveps-grid", default="", help="O3 Layer 1 요소별 하한 ε 후보 (쉼표). 주면 ε 별 개발 구간 점수표 tune_t6_cveps.md")
    ap.add_argument("--aceps-grid", default="", help="O3 Layer 2 관련도 하한 ε_AC 후보 (쉼표). 주면 tune_t6_aceps.md")
    a = ap.parse_args()
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}
    d = run_dir(a.run)
    P = dict(T6_PARAMS)
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    only = {x.strip() for x in a.persons.split(",") if x.strip()}
    persons = sorted({b["holder"] for b in boxes} & (only or {b["holder"] for b in boxes}))
    if not os.path.exists(os.path.join(d, "extract_dev.jsonl")):
        raise SystemExit("extract_dev.jsonl 이 없습니다. extract_stances.py --split Dev 를 먼저 실행하세요.")
    qs = make_queries(d, set(persons), amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    gold = {q["id"]: q["gold"] for q in qs}

    ts = TextSim([x for b in boxes + qs for x in (b["topic"], b["kind"])])
    twins = make_twins(boxes, P, ts, hbo, CONDS)                                # 조건 → 계산기 (eval_t6.py 와 같은 설정)
    own_topics = defaultdict(list)
    for b in boxes:
        own_topics[b["holder"]].append((b["topic"], b["domain"]))
    raw = {c: [] for c in CONDS}
    for q in qs:
        q["seen"] = any(ts(q["topic"], t) >= P["tau_topic"] and dm == q["domain"] for t, dm in own_topics[q["holder"]])
        for c in CONDS:
            r = twins[c].predict(q["holder"], q["topic"], q["kind"], q["domain"], c)
            raw[c].append({"cond": c, "mention_id": q["id"], "person": q["holder"], **r})

    grid = sorted({float(x) for x in a.grid.split(",") if x.strip()} | {P["theta"]})
    res = {}
    for c in CONDS:
        for th in grid:
            rows = [dict(r, pred=cut(r["U"], th)) for r in raw[c]]
            s = summarize(rows, gold)
            res[(c, th)] = (s, "/".join(str(sum(r["pred"] == k for r in rows)) for k in STANCES))
    pick = lambda c: max(grid, key=lambda th: (round(res[(c, th)][0]["macro_f1_all"], 6), -abs(th - P["theta"])))
    by_cond = {c: pick(c) for c in CONDS}
    best = by_cond["O2-HB"]

    maj = majority(boxes)
    preds = [{"cond": "MAJ", "mention_id": q["id"], "person": q["holder"], "pred": maj.get(q["holder"], "지지"), "confidence": "답"} for q in qs]
    preds += [dict(r, pred=cut(r["U"], by_cond[c])) for c in CONDS for r in raw[c]]
    write_jsonl(os.path.join(d, "predictions_t6_dev.jsonl"), preds)
    json.dump({"theta": best, "theta_by_cond": by_cond, "source": "개발 구간 2024-07-01 ~ 2024-12-31 (tune_t6.py)", "criterion": "조건마다 개발 구간 macro-F1 최대",
               "n_dev_queries": len(qs), "dev_macro_f1": {c: round(res[(c, by_cond[c])][0]["macro_f1_all"], 4) for c in CONDS}},
              open(os.path.join(d, "params_t6.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(os.path.join(d, "tune_t6_rows.csv"), ["질의 ID", "사람", "질문", "대상", "종류", "도메인", "처음 보는 대상", "정답"],
              [[q["id"], q["holder"], q.get("question") or "", q["topic"], q["kind"], q["domain"], "예" if not q["seen"] else "", q["gold"]]
               for q in qs])

    L = ["# T6 개발 구간 조정 — 입장 임계값 θ", "",
         f"- 사람: {', '.join(persons)} · 개발 구간 질의 {len(qs)}개 (처음 보는 대상 {sum(not q['seen'] for q in qs)}) · Holdout 은 보지 않음",
         "- 정답: 개발 구간 발화에서 같은 추출기로 뽑은 입장 (LLM, 사람 확인 전)",
         "- 정답 분포: " + ", ".join(f"{s} {sum(g == s for g in gold.values())}" for s in STANCES),
         f"- 기준: 조건마다 개발 구간 macro-F1 최대 (같으면 기본값 {P['theta']:g} 에 가까운 쪽) → " + " · ".join(f"**{c} θ = {by_cond[c]:g}**" for c in CONDS), "",
         "| θ | " + " | ".join(f"{c} macro-F1 | {c} 정확도 | {c} 분포 (지지/조건부/거절)" for c in CONDS) + " |",
         "|---|" + "---|---|---|" * len(CONDS)]
    for th in grid:
        mark = " ← O2-HB" if th == best else " (기본값)" if th == P["theta"] else ""
        L.append(f"| {th:g}{mark} | " + " | ".join(f"{res[(c, th)][0]['macro_f1_all']:.3f} | {res[(c, th)][0]['acc_all']:.3f} | {res[(c, th)][1]}"
                                                  for c in CONDS) + " |")
    L += ["", "| 조건 | 고른 θ | 개발 구간 macro-F1 | 정확도 |", "|---|---|---|---|"]
    for c in CONDS:
        bt = by_cond[c]
        L.append(f"| {c} | {bt:g} | {res[(c, bt)][0]['macro_f1_all']:.3f} | {res[(c, bt)][0]['acc_all']:.3f} |")
    L += ["", "- eval_t6.py 는 위 조건에 각자의 θ, 나머지 조건(O2-simprior 등)에는 O2-HB 의 θ 를 씀"]
    open(os.path.join(d, "tune_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"→ {os.path.join(d, 'params_t6.json')}")
    if a.cveps_grid:
        tune_eps(a.cveps_grid, "cv_eps", d, P, boxes, ts, hbo, qs, gold, grid, persons)
    if a.aceps_grid:
        tune_eps(a.aceps_grid, "ac_eps", d, P, boxes, ts, hbo, qs, gold, grid, persons)


EPS_INFO = {  # 키 → (파일, 제목, 공식 설명)
    "cv_eps": ("tune_t6_cveps.md", "O3 Layer 1 요소별 하한 ε", "Sim = max(λ, √(max(ε,S_C) · max(ε,S_V))) (가중치 없는 기하평균) · λ {lam}"),
    "ac_eps": ("tune_t6_aceps.md", "O3 Layer 2 관련도 하한 ε_AC", "관련도 = 계층 관련도 × max(ε, A·C 겹침) · Layer 1 ε {cv}"),
}


def tune_eps(grid_s, key, d, P, boxes, ts, hbo, qs, gold, grid, persons):
    """O3 의 하한 ε (key = cv_eps 또는 ac_eps) 후보마다: θ 를 다시 고르고 개발 구간 macro-F1 을 잰다. 보고만 한다 (params 는 그대로)."""
    fname, title, formula = EPS_INFO[key]
    egrid = sorted({float(x) for x in grid_s.split(",") if x.strip()} | {P.get(key, 0.0)})
    far = {q["id"] for q in qs if not q["seen"]}
    out = []
    for eps in egrid:
        tw = TwinV3(boxes, dict(P, **{key: eps}), ts, hb_opts=hbo)                # HB 적합은 캐시
        raw = [{"cond": "O3", "mention_id": q["id"], "person": q["holder"],
                **tw.predict(q["holder"], q["topic"], q["kind"], q["domain"], "O3")} for q in qs]
        sc = {th: summarize([dict(r, pred=cut(r["U"], th)) for r in raw], gold) for th in grid}
        th = max(grid, key=lambda t: (round(sc[t]["macro_f1_all"], 6), -abs(t - P["theta"])))
        rows = [dict(r, pred=cut(r["U"], th)) for r in raw]
        sub = [r for r in rows if r["mention_id"] in far]
        sims = [tw.sim(p, q_) for i, p in enumerate(persons) for q_ in persons[i + 1:]]
        out.append((eps, th, sc[th]["macro_f1_all"], summarize(sub, gold)["macro_f1_all"] if sub else None,
                    float(np.mean([r.get("borrowed", 0) for r in rows])), float(np.mean(sims)) if sims else None))
    best = max(out, key=lambda x: (round(x[2], 6), -abs(x[0] - P.get(key, 0.0))))[0]
    L = [f"# T6 개발 구간 — {title}", "",
         "- " + formula.format(lam=P["lam"], cv=P.get("cv_eps", 0)),
         f"- 사람: {', '.join(persons)} · 개발 구간 질의 {len(qs)}개 · Holdout 은 보지 않음 (MR7). ε 마다 θ 를 다시 고름",
         f"- 지금 설정 ε = {P.get(key, 0)} (ftcommon.T6_PARAMS). 이 표는 보고만 한다. 고른 ε 는 T6_PARAMS[\"{key}\"] 에 적는다",
         f"- 개발 구간 macro-F1 최대: ε = {best:g} (같으면 지금 설정에 가까운 쪽)", "",
         "| ε | 고른 θ | macro-F1 전체 | 처음 보는 대상 | 평균 빌린 비중 | 평균 Sim |", "|---|---|---|---|---|---|"]
    for eps, th, f1, f1far, bor, sm in out:
        mark = " (지금 설정)" if abs(eps - P.get(key, 0.0)) < 1e-12 else ""
        mark += " ← 최대" if eps == best else ""
        L.append(f"| {eps:g}{mark} | {th:g} | {f1:.3f} | {'–' if f1far is None else f'{f1far:.3f}'} | {bor:.3f} | "
                 f"{'–' if sm is None else f'{sm:.3f}'} |")
    open(os.path.join(d, fname), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"→ {os.path.join(d, fname)}")


if __name__ == "__main__":
    main()
