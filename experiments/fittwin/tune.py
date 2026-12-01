#!/usr/bin/env python3
"""파라미터 결정 — 개발 구간(2024년 하반기) 언급만 쓴다 (설계 요구 MR7: Holdout은 보지 않음).

python3 experiments/fittwin/tune.py --run mock

1) 격자 탐색: w(가중치 조합) × λ × k × κ × θ 중 Dev macro-F1이 가장 높은 조합 (O1 기준)
2) 확신 문턱: Dev에서 덮는 비중 c의 분포로 c_lo = 하위 20%, c_hi = 하위 60% 지점 (기본값 0.3·0.6보다 높이지는 않음)
   → 확신이 높을수록 정확한지는 Holdout에서 검정한다 (Dev로 맞추지 않음)

출력: params.json, tune_log.csv
"""
import argparse, os, itertools
import numpy as np
from ftcommon import run_dir, read_json, write_json, write_csv, data_dir, load_corpus, split_of, DEFAULT_PARAMS
from infer import Twin, relevance
from metrics import macro_f1

W_GRID = [[1 / 3, 1 / 3, 1 / 3], [0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0, 0.5, 0.5], [0, 0, 1]]
LAM, K, KAPPA, THETA = [0.01, 0.05, 0.1], [10, 20, 40], [1, 2, 4], [0.1, 0.2, 0.3, 0.4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    a = ap.parse_args()
    d = run_dir(a.run)
    _, _, _, mentions = load_corpus(data_dir(a.run, a.data))
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    bmap = read_json(os.path.join(d, "brand_map.json"))
    persons = {b["holder"] for b in graph["boxes"]}
    dev = [m for m in mentions if split_of(m["date"]) == "Dev" and not m.get("sponsored") and m["person"] in persons]
    if len(dev) < 10:
        raise SystemExit(f"개발 구간 언급이 {len(dev)}개뿐이라 정할 수 없습니다. 기본값을 쓰세요 (params.json 없이).")
    gold = [m["polarity"] for m in dev]

    base = Twin(graph, classes, dict(DEFAULT_PARAMS))
    ids = list(bmap)
    R = relevance(base, [bmap[i] for i in ids])                       # 관련성은 파라미터와 무관 → 한 번만
    rel = {bid: R[i] for i, bid in enumerate(ids)}

    log, best = [], (-1, None)
    for w, lam in itertools.product(W_GRID, LAM):                     # Sim이 바뀌는 조합마다 Twin을 새로
        for k, kappa in itertools.product(K, KAPPA):
            P = {**DEFAULT_PARAMS, "w": w, "lam": lam, "k": k, "kappa": kappa, "theta": 0.0}
            tw = Twin(graph, classes, P)
            Us = [tw.predict(m["person"], bmap[m["brand_id"]], rel[m["brand_id"]])["U"] for m in dev]   # θ와 무관한 U
            for th in THETA:                                          # θ는 U에서 바로 바꿔 봄
                pred = ["지지" if u >= th else "거절" if u <= -th else "조건부" for u in Us]
                f = macro_f1(gold, pred)
                log.append([str([round(x, 2) for x in w]), lam, k, kappa, th, round(f, 4)])
                if f > best[0]:
                    best = (f, {"w": w, "lam": lam, "k": k, "kappa": kappa, "theta": th})
    P = {**DEFAULT_PARAMS, **best[1]}
    tw = Twin(graph, classes, P)
    cs = [tw.predict(m["person"], bmap[m["brand_id"]], rel[m["brand_id"]])["c"] for m in dev]
    # 확신 문턱: Dev의 c 분포 하위 20%·60% 지점. 단 기본값(0.3·0.6)보다 높이지 않음 —
    # c가 거의 다 1이면 분위수도 1이 되어 1 미만은 모두 보류가 되기 때문
    P["c_lo"] = min(float(np.quantile(cs, 0.2)), DEFAULT_PARAMS["c_lo"])
    P["c_hi"] = min(float(np.quantile(cs, 0.6)), DEFAULT_PARAMS["c_hi"])
    if P["c_hi"] <= P["c_lo"]:                                        # 순서가 뒤집히면 기본값으로
        P["c_lo"], P["c_hi"] = DEFAULT_PARAMS["c_lo"], DEFAULT_PARAMS["c_hi"]
    P["_tuned_on"] = f"Dev {len(dev)}건 (2024-07~12), macro-F1 {best[0]:.3f}"
    write_json(os.path.join(d, "params.json"), P)
    write_csv(os.path.join(d, "tune_log.csv"), ["w", "λ", "k", "κ", "θ", "Dev macro-F1"], log)
    print(f"정한 값: {best[1]} · c_lo {P['c_lo']:.3f} · c_hi {P['c_hi']:.3f} · Dev macro-F1 {best[0]:.3f} ({len(dev)}건)")


if __name__ == "__main__":
    main()
