#!/usr/bin/env python3
"""T6 상한 실험 (12/07) — "처음 보는 제품이 각 속성에서 어느 쪽인지 알았다면" O3 의 사람 부분(π · β̂)이 거절을 가를 수 있는가.

.venv-st/bin/python experiments/fittwin/oracle_t6.py --run as5

제품 정보 대용 = 그 질의(정답 입장)의 속성 의견에 붙은 A 범주와 방향 dir(+ 좋은 쪽 / − 나쁜 쪽). 감성(좋다·싫다)은 쓰지 않는다.
이 정보는 정답 발화에서 오므로 일부 순환적이다 → **결과가 아니라 상한**으로만 보고한다. API 를 부르지 않는다.

조건 (모두 Dev 에서 θ 를 골라 Holdout 에 적용. 정답 의견에 A 범주가 없는 질의는 O3 의 U 를 그대로 씀)
  O3          지금 모형 (다시 계산)
  OR-pos      제품 위치만: U = 정답 의견 방향의 평균. 사람 정보 없음
  OR-taste    제품 위치 × 본인 취향: U = Σ_f π_g(f) · m_g(f) · β̂(P,f). π_g = 정답 의견 범주 고르게, m_g = 방향 평균
  OR-attr     어떤 속성을 따질지만 앎: O3 의 π 를 정답 범주로 제한 (m · β̂ 는 O3 그대로)
  OR-mix      O3 의 π 그대로, 정답 범주의 m 만 정답 방향으로 바꿈
읽는 법: OR-pos ≫ O3 이면 빠진 것은 제품 정보. OR-taste > OR-pos 이면 본인 취향 β̂ 가 제품 정보 위에 더하는 몫이 있음.
출력: run 폴더 oracle_t6.md (새 파일. 있으면 멈춤, --force 로 덮어씀)
"""
import argparse, csv, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, T6_PARAMS, STANCES  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from metrics import macro_f1  # noqa: E402
from diag_t6 import kappa, f1_of, auc  # noqa: E402

CONDS = ["O3", "OR-pos", "OR-taste", "OR-attr", "OR-mix"]
GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]


def scores(tw, q):
    """질의 하나 → 조건별 U. 정답 범주가 없으면 OR-* 도 O3 의 U."""
    p = q["holder"]
    pi, m, _, _ = tw.votes(p, q["topic"], q["kind"], q["domain"], True)
    bcache = {}

    def b(f):
        if f not in bcache:
            bcache[f] = tw.beta(p, f, q["domain"], "cv")[0]
        return bcache[f]

    def U_of(pi_, m_):
        return sum(w * m_[f] * b(f) for f, w in pi_.items() if b(f) is not None and f in m_)
    u3 = U_of(pi, m)
    g = [(o["cat"], o["dir"]) for o in q.get("opinions") or [] if o.get("cat") and o.get("dir") in (1, -1)]
    if not g:
        return {c: u3 for c in CONDS}, False
    gd = {}
    for f, d in g:
        gd.setdefault(f, []).append(d)
    mg = {f: sum(v) / len(v) for f, v in gd.items()}
    pig = {f: 1 / len(mg) for f in mg}
    r = {"O3": u3, "OR-pos": sum(d for _, d in g) / len(g)}
    # OR-taste: β̂ 가 없는 범주(아무도 말한 적 없음)는 사전 정보가 없으므로 β̂ = 0 → 기여 0
    r["OR-taste"] = sum(w * mg[f] * (b(f) or 0.0) for f, w in pig.items())
    sub = {f: w for f, w in pi.items() if f in mg}
    r["OR-attr"] = U_of({f: w / sum(sub.values()) for f, w in sub.items()}, m) if sub else u3
    r["OR-mix"] = U_of(pi, {**m, **{f: v for f, v in mg.items() if f in m}})
    return r, True


def cut(u, th):
    return "지지" if u >= th else "거절" if u <= -th else "조건부"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = run_dir(a.run)
    out = os.path.join(d, "oracle_t6.md")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    P = dict(T6_PARAMS)
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    dq = make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    hq = make_queries(d, persons, amap, classes)
    ts = TextSim([x for b in boxes + dq + hq for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts={"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0})
    S = {}
    for q in dq + hq:
        S[q["id"]] = scores(tw, q)
    # Dev 에서 조건마다 θ (같으면 0.25 에 가까운 쪽)
    th = {}
    for c in CONDS:
        g = [q["gold"] for q in dq]
        best = max(GRID, key=lambda t: (round(macro_f1(g, [cut(S[q["id"]][0][c], t) for q in dq]), 6), -abs(t - .25)))
        th[c] = best
    rows = {r["질의 ID"]: r for r in csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig"))}
    subsets = [("전체", lambda q: True), ("처음 보는 대상", lambda q: rows.get(q["id"], {}).get("처음 보는 대상") == "예"),
               ("정답 의견에 A 범주가 있는 질의", lambda q: S[q["id"]][1])]
    L = ["# T6 상한 실험 — 제품 위치를 알았다면 (oracle_t6.py)", "",
         f"- run `{a.run}` · Dev 질의 {len(dq)} (θ 고르기) · Holdout 질의 {len(hq)} (채점) · 정답은 LLM 정답 (사람 확인 전)",
         f"- 정답 의견에 A 범주가 있는 질의: Dev {sum(S[q['id']][1] for q in dq)} · Holdout {sum(S[q['id']][1] for q in hq)}. 나머지는 모든 조건이 O3 의 U",
         "- **상한이다.** 제품 위치를 그 질의의 정답 발화에서 가져왔다 (방향만, 감성은 안 씀). 실제 성능으로 보고하지 않는다.",
         "- Dev 에서 고른 θ: " + " · ".join(f"{c} {th[c]}" for c in CONDS), ""]
    for name, f in subsets:
        qs = [q for q in hq if f(q)]
        g = [q["gold"] for q in qs]
        gc = Counter(g)
        L += [f"## {name} (질의 {len(qs)}) · 정답 지지/조건부/거절 = {gc['지지']}/{gc['조건부']}/{gc['거절']}", "",
              "| 조건 | macro-F1 | Cohen κ | F1 지지 | F1 조건부 | F1 거절 | 예측 지지/조건부/거절 | U 평균 지지 / 거절 | AUC 거절 vs 비거절 (−U) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            U = [S[q["id"]][0][c] for q in qs]
            p = [cut(u, th[c]) for u in U]
            pc = Counter(p)
            mu = lambda k: sum(u for u, x in zip(U, g) if x == k) / max(1, gc[k])
            a2 = auc([-u for u, x in zip(U, g) if x == "거절"], [-u for u, x in zip(U, g) if x != "거절"])
            L.append(f"| {c} | {macro_f1(g, p):.3f} | {kappa(g, p):.3f} | {f1_of(g, p, '지지'):.3f} | {f1_of(g, p, '조건부'):.3f} | "
                     f"{f1_of(g, p, '거절'):.3f} | {pc['지지']}/{pc['조건부']}/{pc['거절']} | {mu('지지'):+.2f} / {mu('거절'):+.2f} | "
                     f"{a2:.3f} |" if a2 is not None else "–")
        L.append("")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("→", out)


if __name__ == "__main__":
    main()
