#!/usr/bin/env python3
"""T6 학습 곡선 (12/08 cc62) — Train 자료가 많아지면 O3 가 거절을 더 잘 잡는가. 개발 구간(Dev) 질의로만 본다 (Holdout 안 봄).

.venv-st/bin/python experiments/fittwin/learn_curve_t6.py --run cc62

방법
  사람마다 Train 영상을 무작위로 골라 25% · 50% · 75% 만 남기고(나머지 영상에서 나온 입장 상자는 뺌), 그 상자로 O3 를 다시 만든다.
  100% 는 원래 그대로 한 번. 비율마다 seed 3개 (영상 고르기만 다르고 HB 적합 seed 는 0 고정).
  모든 설정을 같은 Dev 질의(tune_t6.py 와 같음)로 채점한다. θ 는 O3 가 Dev 에서 고른 값(params_t6.json) 고정.
  사람 유사도·관련도·HB 취향은 남은 상자로 다시 계산된다. 코드북(속성 범주)은 Train 전체로 만든 것을 그대로 쓴다 (한계).

출력 (run 폴더): learn_curve_t6.md · learn_curve_t6.csv
  macro-F1 · 정확도 · 거절 F1 · 거절 재현 · 예측 분포 · 질의당 본인 근거 비중 c 평균 · U ≤ −θ 비율
"""
import argparse, csv, json, os, random, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, T6_PARAMS, STANCES  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from metrics import summarize  # noqa: E402


def cut(U, th):
    return "지지" if U >= th else "거절" if U <= -th else "조건부"


def vid(b):
    ev = b.get("evidence") or []
    if isinstance(ev, str):
        ev = [ev]
    return ev[0].rsplit("_", 1)[0] if ev else b["id"]                               # 발화 ID = 영상ID_번호


def f1_of(rows, gold, k):
    tp = sum(r["pred"] == k and gold[r["mention_id"]] == k for r in rows)
    pp = sum(r["pred"] == k for r in rows)
    gp = sum(gold[r["mention_id"]] == k for r in rows)
    p = tp / pp if pp else 0.0
    rc = tp / gp if gp else 0.0
    return (2 * p * rc / (p + rc) if p + rc else 0.0), rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fracs", default="0.25,0.5,0.75")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    a = ap.parse_args()
    d = run_dir(a.run)
    P = dict(T6_PARAMS)
    prm = read_json(os.path.join(d, "params_t6.json"))
    th = (prm.get("theta_by_cond") or {}).get("O3", prm.get("theta", P["theta"]))
    P["theta"] = th
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    qs = make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    gold = {q["id"]: q["gold"] for q in qs}
    ts = TextSim([x for b in boxes + qs for x in (b["topic"], b["kind"])])
    vids = defaultdict(list)
    for b in boxes:
        v = vid(b)
        if v not in vids[b["holder"]]:
            vids[b["holder"]].append(v)
    print(f"Dev 질의 {len(qs)} · Train 상자 {len(boxes)} · 영상 {sum(len(v) for v in vids.values())} · θ {th}", flush=True)

    settings = [(f, s) for f in [float(x) for x in a.fracs.split(",")] for s in [int(x) for x in a.seeds.split(",")]] + [(1.0, 0)]
    out = []
    for f, s in settings:
        keep = set()
        for p, vs in vids.items():
            vs = sorted(vs)
            k = max(1, round(len(vs) * f))
            keep |= set(random.Random(f"{s}-{p}").sample(vs, k)) if f < 1 else set(vs)
        sub = [b for b in boxes if vid(b) in keep]
        tw = TwinV3(sub, P, ts, hb_opts=hbo)
        rows = []
        for q in qs:
            r = tw.predict(q["holder"], q["topic"], q["kind"], q["domain"], "O3")
            rows.append({"mention_id": q["id"], "pred": cut(r["U"], th), "confidence": r["confidence"], "U": r["U"], "c": r["c"]})
        sm = summarize(rows, gold)
        rf1, rrec = f1_of(rows, gold, "거절")
        dist = "/".join(str(sum(r["pred"] == k for r in rows)) for k in STANCES)
        rec = {"비율": f, "seed": s, "상자": len(sub), "macro-F1": round(sm["macro_f1_all"], 4), "정확도": round(sm["acc_all"], 4),
               "거절 F1": round(rf1, 4), "거절 재현": round(rrec, 4), "예측 분포": dist,
               "본인 근거 c 평균": round(sum(r["c"] for r in rows) / len(rows), 4),
               "U≤−θ 비율": round(sum(r["U"] <= -th for r in rows) / len(rows), 4)}
        out.append(rec)
        print(rec, flush=True)

    with open(os.path.join(d, "learn_curve_t6.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    gd = "/".join(str(sum(g == k for g in gold.values())) for k in STANCES)
    L = ["# T6 학습 곡선 — Train 자료 양에 따른 O3 (Dev 질의, Holdout 안 봄)", "",
         f"- Dev 질의 {len(qs)}개 · 정답 분포 (지지/조건부/거절) {gd} · θ = {th} 고정 (O3 가 Dev 에서 고른 값)",
         "- 사람마다 Train 영상을 무작위로 골라 그 비율만 남김 (seed 3개, 100% 는 1번). HB 적합 seed 0 고정",
         "- 코드북은 Train 전체로 만든 것을 그대로 씀 → 적은 비율 쪽이 실제보다 조금 유리할 수 있음",
         "- 정답·상자 모두 LLM(Claude) 추출, 사람 확인 전", "",
         "| Train 비율 | 상자 수 (평균) | macro-F1 (평균 [최소, 최대]) | 정확도 | 거절 F1 | 거절 재현 | 거절 예측 수 | 본인 근거 c | U ≤ −θ 비율 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f in sorted({r["비율"] for r in out}):
        g = [r for r in out if r["비율"] == f]
        m = lambda k: sum(r[k] for r in g) / len(g)
        mf = [r["macro-F1"] for r in g]
        nrej = sum(int(r["예측 분포"].split("/")[2]) for r in g) / len(g)
        L.append(f"| {f:.0%} | {m('상자'):.0f} | {m('macro-F1'):.3f} [{min(mf):.3f}, {max(mf):.3f}] | {m('정확도'):.3f} | {m('거절 F1'):.3f} | "
                 f"{m('거절 재현'):.3f} | {nrej:.1f} | {m('본인 근거 c 평균'):.3f} | {m('U≤−θ 비율'):.3f} |")
    L += ["", "## 설정별", "", "| 비율 | seed | 상자 | macro-F1 | 정확도 | 거절 F1 | 거절 재현 | 예측 분포 |", "|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['비율']:.0%} | {r['seed']} | {r['상자']} | {r['macro-F1']:.3f} | {r['정확도']:.3f} | {r['거절 F1']:.3f} | {r['거절 재현']:.3f} | {r['예측 분포']} |")
    open(os.path.join(d, "learn_curve_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
