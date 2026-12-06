#!/usr/bin/env python3
"""T6 진단 (12/07, 교수 검수 1·3순위) — 이미 낸 예측을 읽기만 해서 '우연 수준과 비교'·'거절을 맞히나'를 본다. API 를 부르지 않는다.

.venv-st/bin/python experiments/fittwin/diag_t6.py --run as5 --main O3

읽는 것 (run 폴더): eval_t6_rows.csv (질의·정답·처음 보는 대상·경험 단계), predictions_t6.jsonl, predictions_t6_baselines.jsonl(있으면),
                     params_t6.json(있으면, 주 조건의 θ)
보고 (diag_t6.md, 새 파일. 이미 있으면 멈춤 — --force 로 덮어씀)
  1) 우연 기준: 정답 비율대로 무작위로 찍기(층화 무작위)의 macro-F1 분포 (평균 · 95% 구간). 이론값은 클래스 수와 같은 1/3 근처.
  2) 조건별: macro-F1 · Cohen κ · 클래스별 F1(지지 · 조건부 · 거절) · 예측 분포 · 순열 검정 p
     (그 조건의 예측을 질의끼리 섞어 예측 분포는 그대로 두고 정답과의 연결만 끊음 → '정답과 무관한 찍기'보다 나은가)
  3) 2진 지표: 지지 vs 비지지(조건부+거절) macro-F1 — 거절 0 문제와 떼어 신호를 봄
  4) 판단 점수 U 가 있는 조건: 정답별 U 평균, AUC(지지 vs 비지지 = U, 거절 vs 비거절 = −U), U ≤ −θ 인 질의 수
  5) 주 조건 − 각 조건 짝지은 부트스트랩(2000번) 구간과 p, Holm 보정 (한 부분집합 안의 비교들을 한 묶음으로)
  6) 주 조건 혼동행렬
부분집합: 전체 · 처음 보는 대상 · ③·④ (같은 종류를 말한 적 없음)
"""
import argparse, csv, json, os, random, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_jsonl, STANCES  # noqa: E402
from metrics import macro_f1  # noqa: E402

N_BOOT = 2000


def kappa(g, p):
    n = len(g)
    po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum((g.count(k) / n) * (p.count(k) / n) for k in STANCES)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def f1_of(g, p, k):
    tp = sum(a == k and b == k for a, b in zip(g, p))
    fp = sum(a != k and b == k for a, b in zip(g, p))
    fn = sum(a == k and b != k for a, b in zip(g, p))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def bin_f1(g, p):
    b = lambda x: "지지" if x == "지지" else "비지지"
    gb, pb = [b(x) for x in g], [b(x) for x in p]
    return sum(f1_of(gb, pb, k) for k in ("지지", "비지지")) / 2


def auc(pos, neg):
    """Mann–Whitney: 양성 점수가 음성 점수보다 클 확률 (같으면 0.5)."""
    if not pos or not neg:
        return None
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i = {}, 0
    while i < len(s):                                         # 같은 값은 평균 순위
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        for k in range(i, j):
            rank[k] = (i + j + 1) / 2
        i = j
    rp = sum(rank[k] for k, (_, lab) in enumerate(s) if lab == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def chance(g, rng):
    """층화 무작위: 정답 비율대로 독립으로 찍은 예측의 macro-F1 분포."""
    xs = []
    for _ in range(N_BOOT):
        p = rng.choices(STANCES, weights=[g.count(k) for k in STANCES], k=len(g))
        xs.append(macro_f1(g, p))
    xs.sort()
    return sum(xs) / len(xs), xs[int(.025 * N_BOOT)], xs[int(.975 * N_BOOT) - 1]


def perm_p(g, p, rng):
    obs, q, ge = macro_f1(g, p), list(p), 0
    for _ in range(N_BOOT):
        rng.shuffle(q)
        ge += macro_f1(g, q) >= obs
    return (ge + 1) / (N_BOOT + 1)


def boot(g, a, b, rng):
    n, d = len(g), []
    for _ in range(N_BOOT):
        s = [rng.randrange(n) for _ in range(n)]
        gg = [g[i] for i in s]
        d.append(macro_f1(gg, [a[i] for i in s]) - macro_f1(gg, [b[i] for i in s]))
    d.sort()
    pt = macro_f1(g, a) - macro_f1(g, b)
    p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / N_BOOT
    return pt, d[int(.025 * N_BOOT)], d[int(.975 * N_BOOT) - 1], min(1.0, p)


def holm(ps):
    """Holm–Bonferroni 보정 p (원래 순서로)."""
    m, order = len(ps), sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--main", default="O3", help="주 조건 (비교의 기준)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = run_dir(a.run)
    out_p = os.path.join(d, "diag_t6.md")
    if os.path.exists(out_p) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out_p}")
    rows = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    qids = [r["질의 ID"] for r in rows]
    gold = {r["질의 ID"]: r["정답"] for r in rows}
    subsets = {"전체": set(qids),
               "처음 보는 대상": {r["질의 ID"] for r in rows if r["처음 보는 대상"] == "예"},
               "③·④ 같은 종류를 말한 적 없음": {r["질의 ID"] for r in rows if r["본인 경험 단계"] in ("③", "④")}}
    preds = {}
    for f in ("predictions_t6.jsonl", "predictions_t6_baselines.jsonl"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            for x in read_jsonl(p):
                preds.setdefault(x["cond"], {})[x["mention_id"]] = x
    conds = [c for c in preds if all(q in preds[c] for q in qids)]
    if a.main not in conds:
        raise SystemExit(f"주 조건 {a.main} 의 예측이 없습니다")
    pj = os.path.join(d, "params_t6.json")
    th = (json.load(open(pj)).get("theta_by_cond", {}) if os.path.exists(pj) else {}).get(a.main, 0.25)

    L = ["# T6 진단 — 우연 수준 비교 · 클래스별 성능 · 판단 점수 U (diag_t6.py)", "",
         f"- run `{a.run}` · 질의 {len(qids)} · 주 조건 **{a.main}** (θ {th}) · 정답은 eval_t6_rows.csv 의 정답 (사람 확인 전이면 LLM 정답)",
         f"- 부트스트랩·순열·무작위 모두 {N_BOOT}번, seed 0. API 를 부르지 않음 (이미 낸 예측만 읽음)", ""]
    for name, ids in subsets.items():
        ids = [q for q in qids if q in ids]
        g = [gold[q] for q in ids]
        rng = random.Random(0)
        cm, clo, chi = chance(g, rng)
        gd = Counter(g)
        L += [f"## {name} (질의 {len(ids)}) · 정답 지지/조건부/거절 = {gd['지지']}/{gd['조건부']}/{gd['거절']}", "",
              f"**우연 기준 (층화 무작위) macro-F1 = {cm:.3f} [{clo:.3f}, {chi:.3f}]** — 이 구간 안의 조건은 '정답 비율대로 찍기'와 구별되지 않는다.", "",
              "| 조건 | macro-F1 | 우연 대비 | Cohen κ | F1 지지 | F1 조건부 | F1 거절 | 2진 F1 (지지 vs 비지지) | 예측 지지/조건부/거절 | 순열 p |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in conds:
            p = [preds[c][q]["pred"] for q in ids]
            mf, pc = macro_f1(g, p), Counter(p)
            L.append(f"| {'**' + c + '**' if c == a.main else c} | {mf:.3f} | {mf - cm:+.3f} | {kappa(g, p):.3f} | {f1_of(g, p, '지지'):.3f} | "
                     f"{f1_of(g, p, '조건부'):.3f} | {f1_of(g, p, '거절'):.3f} | {bin_f1(g, p):.3f} | {pc['지지']}/{pc['조건부']}/{pc['거절']} | "
                     f"{perm_p(g, p, random.Random(1)):.4f} |")
        # 판단 점수 U
        uc = [c for c in conds if all(isinstance(preds[c][q].get("U"), (int, float)) for q in ids) and c != "MAJ"]
        if uc:
            L += ["", "**판단 점수 U** (계산형 조건만). AUC 0.5 = 정답과 무관.", "",
                  "| 조건 | U 평균 지지 | U 평균 조건부 | U 평균 거절 | AUC 지지 vs 비지지 (U) | AUC 거절 vs 비거절 (−U) | U ≤ −θ 질의 수 |",
                  "|---|---|---|---|---|---|---|"]
            for c in uc:
                U = {q: preds[c][q]["U"] for q in ids}
                m = {k: [U[q] for q in ids if gold[q] == k] for k in STANCES}
                mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
                a1 = auc(m["지지"], m["조건부"] + m["거절"])
                a2 = auc([-u for u in m["거절"]], [-u for u in m["지지"] + m["조건부"]])
                L.append(f"| {c} | {mean(m['지지']):.3f} | {mean(m['조건부']):.3f} | {mean(m['거절']):.3f} | "
                         f"{a1:.3f} | {a2:.3f} | {sum(U[q] <= -th for q in ids)} |")
        # 주 조건 − 각 조건 (Holm)
        others = [c for c in conds if c != a.main]
        res = [boot(g, [preds[a.main][q]["pred"] for q in ids], [preds[c][q]["pred"] for q in ids], random.Random(2)) for c in others]
        adj = holm([r[3] for r in res])
        L += ["", f"**{a.main} − 각 조건** (macro-F1, 짝지은 부트스트랩 95% 구간 · 양쪽 p · Holm 보정 p, 이 부분집합의 {len(others)}개 비교를 한 묶음으로)", "",
              "| 비교 | 차이 | 95% 구간 | p | Holm p |", "|---|---|---|---|---|"]
        for c, r, ap_ in zip(others, res, adj):
            L.append(f"| {a.main} − {c} | {r[0]:+.3f} | [{r[1]:+.3f}, {r[2]:+.3f}] | {r[3]:.3f} | {ap_:.3f}{' ✓' if ap_ < .05 else ''} |")
        L.append("")
    # 혼동행렬 (전체)
    g = [gold[q] for q in qids]
    p = [preds[a.main][q]["pred"] for q in qids]
    L += [f"## {a.main} 혼동행렬 (전체)", "", "| 정답 \\ 예측 | " + " | ".join(STANCES) + " | 합 |", "|---|---|---|---|---|"]
    for k in STANCES:
        r = [sum(x == k and y == j for x, y in zip(g, p)) for j in STANCES]
        L.append(f"| {k} | " + " | ".join(map(str, r)) + f" | {sum(r)} |")
    L += ["", "읽는 법: macro-F1 은 세 클래스 F1 의 평균이라, 거절 F1 이 0 이면 최대가 약 0.67 로 묶인다. "
          "층화 무작위의 기대 macro-F1 은 클래스 비율과 상관없이 약 1/3 이다 (각 클래스 F1 기대값 ≈ 그 클래스 비율)."]
    open(out_p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("→", out_p)


if __name__ == "__main__":
    main()
