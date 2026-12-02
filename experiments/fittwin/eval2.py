#!/usr/bin/env python3
"""평가 2 — 처음 보는 브랜드 입장 예측 (TH2, 덱 Figure 6·7). Holdout(2025년 이후) 비협찬 언급만 채점한다.

python3 experiments/fittwin/eval2.py --run mock                  # 예측 비교 + 판단 구조 비교(H2f)
python3 experiments/fittwin/eval2.py --run mock --no-h2f

1) 예측 비교: 조건마다 3분류 macro-F1, 커버리지, 답한 문항 정확도, 확신(답/단서/보류)별 정확도
   O1 − 각 조건의 macro-F1 차이를 같은 문항끼리 짝지은 95% 부트스트랩 구간으로
2) 판단 구조 비교 (H2f) — 정답률이 같아도 '같은 이유'로 판단했는지
   - 속성: 2명 이상 공유 A 클래스 중 많이 쓴 6개(없으면 5·4개)
   - 실제 점수: Holdout 언급의 입장(거절<조건부<지지)을 브랜드 특징(0/1)으로 설명하는 순서형 로짓 계층 모형
     (h2f_ordinal.py, PyMC). 특징별 점수 = 사람 × 특징 계수의 사후 평균
   - 트윈 점수: 가상 브랜드 프로필 16개(2^(6−2) 부분요인설계: E=ABC, F=BCD)에 각 조건이 답한 입장에 같은 모형
   - --h2f-model linear 로 예전 선형 근사(사람별 계수를 전체 계수 쪽으로 당긴 능형 회귀)도 돌릴 수 있음 (비교·점검용)
   - 탐색적 표시: 사람 3명 미만이거나, 한 사람당 언급 수의 중앙값이 특징 수의 2배 미만이거나, 수렴 점검(R̂ > 1.05 또는 발산)에 걸리면
   - 지표: 특징별 점수 부호 일치율, 사람별 순위 상관(스피어만) 평균, 가장 크게 반응하는 특징 일치율
   - 사람별 Holdout 언급이 --min-mentions 보다 적으면 그 사람은 빼고, 남은 사람이 3명 미만이면 '탐색적'으로 표시

출력: eval2.md, eval2_metrics.csv, h2f.csv
"""
import argparse, os, glob, itertools, warnings
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from ftcommon import (run_dir, read_json, read_jsonl, write_csv, data_dir, load_corpus, load_params, split_of,
                      STANCE_SCORE, sim_matrix, get_llm)
from metrics import summarize, paired_bootstrap
from infer import Twin, query_text
from brand_map import feature_signs

ORDER = ["최다범주", "G3", "B0", "B1", "O1", "O1-list", "O1-noborrow", "O1-Vonly", "O1-pol"]


# ---------------- 부분요인설계 ----------------
def design(n_attr):
    """16개 프로필의 0/1 행렬. 6개: 2^(6−2) (E=ABC, F=BCD), 5개: 2^(5−1) (E=ABCD), 4개: 2^4 전부."""
    base = np.array(list(itertools.product([0, 1], repeat=4)))      # A,B,C,D 16행
    pm = 2 * base - 1                                                 # 0/1 → −1/+1 로 바꿔 곱하기
    if n_attr == 6:
        E, F = pm[:, 0] * pm[:, 1] * pm[:, 2], pm[:, 1] * pm[:, 2] * pm[:, 3]
        return np.column_stack([base, (E + 1) // 2, (F + 1) // 2])
    if n_attr == 5:
        E = pm[:, 0] * pm[:, 1] * pm[:, 2] * pm[:, 3]
        return np.column_stack([base, (E + 1) // 2])
    return base[:, :n_attr] if n_attr <= 4 else base


def shrunk_coefs(X_by_p, y_by_p, alpha=2.0):
    """사람별 계수를 전체 계수 쪽으로 당긴 선형 회귀 (절편 포함, 계층 모형의 근사).
       전체: 모든 사람 자료를 합친 최소제곱 → β_pool
       사람: argmin ||y − Xβ||² + α||β − β_pool||²  (자료가 적을수록 β_pool에 가까워짐)"""
    Xa = np.vstack([np.column_stack([np.ones(len(X)), X]) for X in X_by_p.values()])
    ya = np.concatenate(list(y_by_p.values()))
    pool = np.linalg.lstsq(Xa, ya, rcond=None)[0]                     # 전체 계수
    out = {}
    for p, X in X_by_p.items():
        Xp = np.column_stack([np.ones(len(X)), X])
        A = Xp.T @ Xp + alpha * np.eye(Xp.shape[1])
        out[p] = np.linalg.solve(A, Xp.T @ y_by_p[p] + alpha * pool)[1:]   # 절편 빼고 특징 계수만
    return out


def structure_metrics(real, twin):
    """real·twin: {사람: 계수 벡터} → 부호 일치율, 순위 상관 평균, 최대 특징 일치율."""
    ps = [p for p in real if p in twin]
    sign = [np.sign(r) == np.sign(t) for p in ps for r, t in zip(real[p], twin[p]) if abs(r) > 1e-6]
    with warnings.catch_warnings():                                   # 트윈 계수가 모두 같으면(상수) 상관이 정의되지 않음 → nan으로 두고 뺌
        warnings.simplefilter("ignore")
        rhos = [spearmanr(real[p], twin[p]).correlation for p in ps]
    rhos = [x for x in rhos if x == x]                                # nan(상수 벡터) 제외
    top = [int(np.argmax(np.abs(real[p])) == np.argmax(np.abs(twin[p]))) for p in ps]
    return (float(np.mean(sign)) if sign else float("nan"), float(np.mean(rhos)) if rhos else float("nan"),
            float(np.mean(top)) if top else float("nan"), len(ps))


def fit_ordinal_by_person(fit, X_by_p, y_by_p, keep, a):
    """사람별 자료를 하나로 쌓아 계층 모형을 한 번 맞추고, {사람: 특징 계수} 로 돌려준다.
       입장 점수 −1/0/+1 → 순서 범주 0/1/2."""
    X = np.vstack([X_by_p[p] for p in keep])                          # 모든 사람의 특징 행렬을 쌓음
    y = np.concatenate([np.asarray(y_by_p[p]) for p in keep]).astype(int) + 1   # −1/0/+1 → 0/1/2
    pidx = np.concatenate([[i] * len(X_by_p[p]) for i, p in enumerate(keep)])  # 각 행의 사람 번호
    r = fit(X, y, pidx, len(keep), draws=a.draws, tune=a.tune, chains=a.chains, seed=0)
    return {"coefs": {p: r["beta"][i] for i, p in enumerate(keep)}, "rhat_max": r["rhat_max"], "divergences": r["divergences"]}


def h2f(a, d, ddir, gold_rows, bmap, persons_meta, cond_names):
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    shared = sorted([c for c in classes["A"] if c["status"] == "클래스"], key=lambda c: -c["n"])
    n_attr = 6 if len(shared) >= 6 else 5 if len(shared) == 5 else min(4, len(shared))
    if n_attr < 2:
        return ["판단 구조 비교: 공유 특징 클래스가 2개 미만이라 건너뜀"], []
    attrs = shared[:n_attr]
    aid = [c["id"] for c in attrs]
    # 실제 점수: Holdout 언급 → (브랜드 특징 0/1, 입장 점수)
    X_by_p, y_by_p = {}, {}
    for m in gold_rows:
        sg = feature_signs(bmap[m["brand_id"]])                       # 클래스 → +1(내세움) / −1(반대를 내세움)
        X_by_p.setdefault(m["person"], []).append([sg.get(x, 0) for x in aid])   # 언급 안 했으면 0
        y_by_p.setdefault(m["person"], []).append(STANCE_SCORE[m["polarity"]])
    keep = [p for p in X_by_p if len(X_by_p[p]) >= a.min_mentions]
    X_by_p = {p: np.array(X_by_p[p]) for p in keep}
    y_by_p = {p: np.array(y_by_p[p], dtype=float) for p in keep}
    if not keep:
        return [f"판단 구조 비교: Holdout 언급이 {a.min_mentions}개 이상인 사람이 없어 건너뜀"], []
    notes = []                                                        # 탐색적으로 내리는 이유들
    if a.h2f_model == "ordinal":
        from h2f_ordinal import fit
        real_fit = fit_ordinal_by_person(fit, X_by_p, y_by_p, keep, a)  # 순서형 로짓 계층 모형
        real = real_fit["coefs"]
        if real_fit["rhat_max"] > 1.05 or real_fit["divergences"] > 0:
            notes.append(f"실제 점수 수렴 점검 걸림 (R̂ 최대 {real_fit['rhat_max']:.3f}, 발산 {real_fit['divergences']})")
    else:
        real = shrunk_coefs(X_by_p, y_by_p)                           # 선형 근사 (예전 방식)
    med = float(np.median([len(X_by_p[p]) for p in keep]))
    if len(keep) < 3:
        notes.append("사람 3명 미만")
    if med < 2 * n_attr:
        notes.append(f"한 사람당 Holdout 언급 중앙값 {med:.0f}개 < 특징 수의 2배({2 * n_attr})")

    D = design(n_attr)                                                # 16 × n_attr
    twin = Twin(graph, classes, load_params(a.run))
    out_rows, lines = [], []
    profiles = []
    for p in keep:
        cat = Counter(b["category"] for b in twin.bp[p]).most_common(1)[0][0]   # 그 사람이 가장 많이 말한 범주
        for row in D:
            f_on = [attrs[i] for i in range(n_attr) if row[i]]
            profiles.append((p, {"category": cat, "features": [{"tag": c["label"]} for c in f_on],
                                 "feature_classes": [c["id"] for c in f_on], "feature_signs": [1] * len(f_on), "values": []}))
    R = sim_matrix([query_text(bm) for _, bm in profiles], twin.btext, "H2f 가상 프로필 관련성")
    llm = get_llm("generation") if any(c in cond_names for c in ("B0", "B1")) else None
    from baselines import ask
    for cond in [c for c in ["O1", "O1-list", "O1-noborrow", "B0", "B1"] if c in cond_names]:
        ys = {p: [] for p in keep}
        for i, (p, bm) in enumerate(profiles):
            if cond.startswith("O1"):
                s = twin.predict(p, bm, R[i], cond)["pred"]
            else:                                                     # LLM 기준선: 가상 브랜드 문구로 물음
                txt = f"{bm['category']} 제품. 특징: " + (", ".join(f["tag"] for f in bm["features"]) or "특별한 특징 없음")
                block = f"{persons_meta[p]['pseudonym']} — {persons_meta[p]['intro']}"   # B1도 여기서는 소개만 (발췌는 예측 단계에서 평가)
                s, _ = ask(llm, block, txt, f"H2f{cond}{p}{i}")
            ys[p].append(STANCE_SCORE[s])
        conv = ""
        if a.h2f_model == "ordinal":                                  # 트윈 답에도 같은 모형
            tf = fit_ordinal_by_person(fit, {p: D for p in keep}, {p: np.array(ys[p]) for p in keep}, keep, a)
            tw = tf["coefs"]
            conv = f"{tf['rhat_max']:.3f} / {tf['divergences']}"
        else:
            tw = {p: np.linalg.lstsq(np.column_stack([np.ones(16), D]), np.array(ys[p]), rcond=None)[0][1:] for p in keep}
        sg, rho, top, n = structure_metrics(real, tw)
        out_rows.append([cond, n, round(sg, 3), round(rho, 3), round(top, 3), conv])
    tag = " (탐색적)" if notes else ""
    model_line = ("실제·트윈 점수 모두 순서형 로짓 계층 모형(PyMC)의 사후 평균입니다." if a.h2f_model == "ordinal"
                  else "실제·트윈 점수는 선형 근사(사람별 계수를 전체 계수 쪽으로 당긴 능형 회귀)입니다 — 점검용.")
    lines += [f"## 판단 구조 비교 (H2f){tag}", "",
              f"속성 {n_attr}개: " + ", ".join(f"{c['id']} {c['label']}" for c in attrs) + f" · 사람 {len(keep)}명 · 가상 프로필 16개", "",
              model_line, ""]
    if a.h2f_model == "ordinal":
        lines += [f"실제 점수 수렴: R̂ 최대 {real_fit['rhat_max']:.3f}, 발산 {real_fit['divergences']}", ""]
    if notes:
        lines += ["탐색적으로 보고하는 이유: " + "; ".join(notes), ""]
    lines += ["| 조건 | 사람 수 | 부호 일치율 | 순위 상관 | 최대 특징 일치 | 트윈 모형 R̂ 최대 / 발산 |", "|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5] or '-'} |" for r in out_rows]
    return lines, out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--no-h2f", action="store_true")
    ap.add_argument("--min-mentions", type=int, default=5, help="H2f에 넣을 사람의 최소 Holdout 언급 수")
    ap.add_argument("--h2f-model", default="ordinal", choices=["ordinal", "linear"],
                    help="ordinal: 순서형 로짓 계층 모형(PyMC, 덱 기준) / linear: 예전 선형 근사(점검용)")
    ap.add_argument("--draws", type=int, default=1000, help="PyMC 사후 표본 수 (체인마다)")
    ap.add_argument("--tune", type=int, default=1000, help="PyMC 적응 단계 표본 수")
    ap.add_argument("--chains", type=int, default=2)
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = data_dir(a.run, a.data)
    persons_meta, _, _, mentions = load_corpus(ddir)
    hold = [m for m in mentions if split_of(m["date"]) == "Holdout" and not m.get("sponsored")]   # 채점은 Holdout만
    gold = {m["mention_id"]: m["polarity"] for m in hold}
    preds = {}
    for p in glob.glob(os.path.join(d, "predictions_*.jsonl")):
        rows = [r for r in read_jsonl(p) if r["mention_id"] in gold]
        if rows:
            preds[rows[0]["cond"]] = rows
    conds = [c for c in ORDER if c in preds] + [c for c in preds if c not in ORDER]

    lines = ["# 평가 2 — 처음 보는 브랜드 입장 예측", "",
             f"Holdout 비협찬 언급 {len(hold)}건 · 정답 분포 " + ", ".join(f"{k} {v}" for k, v in Counter(gold.values()).items()), "",
             "| 조건 | macro-F1 (전체) | 커버리지 | 답한 문항 정확도 | 답 | 단서 | 보류 |", "|---|---|---|---|---|---|---|"]
    rows = []
    for c in conds:
        s = summarize(preds[c], gold)
        bc = {k: f"{v[0]:.2f} (n={v[1]})" for k, v in s["acc_by_conf"].items()}
        lines.append(f"| {c} | {s['macro_f1_all']:.3f} | {s['coverage']:.2f} | {s['acc_answered']:.3f} | {bc.get('답', '-')} | {bc.get('단서', '-')} | {bc.get('보류', '-')} |")
        rows.append([c, s["n"], round(s["macro_f1_all"], 4), round(s["coverage"], 4), round(s["acc_answered"], 4),
                     round(s["macro_f1_answered"], 4)])
    if "O1" in preds:
        lines += ["", "## O1 − 다른 조건 (macro-F1, 같은 문항끼리 짝지은 95% 부트스트랩)", "", "| 비교 | 차이 | 95% 구간 |", "|---|---|---|"]
        for c in conds:
            if c != "O1":
                r = paired_bootstrap(preds["O1"], preds[c], gold)
                if r:
                    lines.append(f"| O1 − {c} | {r[0]:+.3f} | [{r[1]:+.3f}, {r[2]:+.3f}] |")
    write_csv(os.path.join(d, "eval2_metrics.csv"), ["조건", "n", "macro-F1 전체", "커버리지", "답한 문항 정확도", "답한 문항 macro-F1"], rows)
    if not a.no_h2f:
        bmap = read_json(os.path.join(d, "brand_map.json"))
        hl, hrows = h2f(a, d, ddir, hold, bmap, persons_meta, conds)
        lines += [""] + hl
        write_csv(os.path.join(d, "h2f.csv"), ["조건", "사람 수", "부호 일치율", "순위 상관", "최대 특징 일치", "트윈 모형 R̂ 최대 / 발산"], hrows)
    open(os.path.join(d, "eval2.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
