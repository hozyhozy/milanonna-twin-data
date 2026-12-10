#!/usr/bin/env python3
"""T6 + 실제 제품 정보 (12/07) — 웹에서 모은 제품 속성 위치(m_제품)를 넣으면 거절을 가를 수 있는가.

.venv-st/bin/python experiments/fittwin/product_eval_t6.py --run as5

읽는 것 (run 폴더)
  product_info/out_*.jsonl     대상 번호별 수집 결과 (Claude 가 웹 검색으로 모음 — 사람 확인 전). attrs = [{cat, pos(+/-/중간), src_kind}]
  labeling/5_제품정보_수집.xlsx 대상 번호 ↔ 질의 ID (우선 표본 대상만 씀)
  extract_dev.jsonl · extract_holdout.jsonl · graph.json (질의와 O3), eval_t6_rows.csv (처음 보는 대상)
조건 (제품 정보가 없는 질의는 모든 조건이 O3 의 U 를 그대로 씀. oracle_t6.py 와 같은 계산)
  O3        지금 모형
  PR-pos    제품 위치만: U = 제품 속성 방향의 평균. 사람 정보 없음  ← '트윈 없이 제품 정보만' 기준선
  PR-taste  제품 위치 × 본인 취향 β̂: U = Σ π_g · m_g · β̂(P,f)
  PR-mix    O3 의 π 그대로, 제품 정보가 있는 범주의 m 만 바꿈
  PR-rev    리뷰 요약에서 온 속성만 쓴 PR-pos
  OR-pos · OR-taste  같은 질의의 상한 (정답 발화의 방향) — 비교용
θ: 우선 표본 Dev 질의에서 조건마다 고름. 표본이 작아 흔들릴 수 있어 O3 의 θ(params_t6.json) 로 자른 결과도 같이 냄.
출력: product_eval_t6.md (새 파일. 있으면 멈춤, --force)
(12/07) 축 run: --info-dir · --pattern · --form 으로 수집 결과와 양식을 다른 곳에서 읽는다
  예) --run as5_axis --pattern "out_*_0*.jsonl" --form experiments/runs/fittwin/as5/labeling/5_제품정보_수집.xlsx
  코드북이 축 방식이면 pos 는 '축의 어느 끝(사실)'이고, '취향 축 속성이 있는 질의' 부분집합을 더 본다.
"""
import argparse, csv, glob, json, os, random, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, T6_PARAMS, STANCES  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from metrics import macro_f1  # noqa: E402
from diag_t6 import kappa, f1_of, auc  # noqa: E402
from oracle_t6 import scores, cut, GRID  # noqa: E402

CONDS = ["O3", "PR-pos", "PR-taste", "PR-mix", "PR-rev", "OR-pos", "OR-taste"]


def load_products(d, min_conf, info_dir="", pattern="out_*.jsonl"):
    P = {}
    for f in sorted(glob.glob(os.path.join(info_dir or os.path.join(d, "product_info"), pattern))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            ok = x.get("type") in ("제품", "브랜드·라인", "일반 종류") and x.get("after_video") is not True
            if x.get("type") in ("제품", "브랜드·라인") and min_conf == "중간" and x.get("id_confidence") not in ("높음", "중간"):
                ok = False
            def att(kinds):
                return [(a["cat"], 1 if a["pos"] == "+" else -1) for a in x.get("attrs") or []
                        if a.get("pos") in ("+", "-") and a.get("cat") and (kinds is None or a.get("src_kind") in kinds)]
            P[x["no"]] = {"type": x.get("type"), "all": att(None) if ok else [], "rev": att({"리뷰 요약"}) if ok else []}
    if not P:
        raise SystemExit(f"수집 결과가 없습니다: {info_dir or os.path.join(d, 'product_info')}/{pattern}")
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--min-conf", default="중간", help="제품 · 브랜드 식별 확실도 하한 (중간 / 낮음)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--info-dir", default="", help="수집 결과 폴더 (기본: run/product_info)")
    ap.add_argument("--pattern", default="out_*.jsonl", help="수집 결과 파일 이름 패턴")
    ap.add_argument("--form", default="", help="대상 ↔ 질의 양식 xlsx (기본: run/labeling/5_제품정보_수집.xlsx)")
    a = ap.parse_args()
    d = run_dir(a.run)
    out = os.path.join(d, "product_eval_t6.md")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    from openpyxl import load_workbook
    ws = load_workbook(a.form or os.path.join(d, "labeling", "5_제품정보_수집.xlsx"), read_only=True)["수집 목록"]
    q2t = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[1] == "예":
            for qid in str(r[10]).split(" · "):
                q2t[qid.strip()] = r[0]
    prods = load_products(d, a.min_conf, a.info_dir, a.pattern)
    book = read_json(os.path.join(d, "codebook.json"))
    taste = {c["id"] for cats in book["domains"].values() for c in (cats["categories"] if isinstance(cats, dict) else cats)
             if c.get("kind") == "취향"} if book.get("axis") else set()
    P = dict(T6_PARAMS)
    pj = os.path.join(d, "params_t6.json")
    th_o3 = json.load(open(pj)).get("theta_by_cond", {}).get("O3", P["theta"]) if os.path.exists(pj) else P["theta"]
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    dq = [q for q in make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ") if q["id"] in q2t]
    hq = [q for q in make_queries(d, persons, amap, classes) if q["id"] in q2t]
    ts = TextSim([x for b in boxes + dq + hq for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts={"draws": 1000, "tune": 1000, "chains": 2, "seed": 0})
    S, has = {}, {}
    for q in dq + hq:
        pr = prods.get(q2t[q["id"]], {"all": [], "rev": [], "type": None})
        o, _ = scores(tw, q)                                                       # 상한 (정답 발화)
        p1, h1 = scores(tw, dict(q, opinions=[{"cat": c, "dir": v} for c, v in pr["all"]]))
        p2, _ = scores(tw, dict(q, opinions=[{"cat": c, "dir": v} for c, v in pr["rev"]]))
        S[q["id"]] = {"O3": o["O3"], "PR-pos": p1["OR-pos"], "PR-taste": p1["OR-taste"], "PR-mix": p1["OR-mix"],
                      "PR-rev": p2["OR-pos"], "OR-pos": o["OR-pos"], "OR-taste": o["OR-taste"]}
        has[q["id"]] = (h1, pr["type"], any(c in taste for c, _ in pr["all"]))
    th = {}
    for c in CONDS:
        g = [q["gold"] for q in dq]
        th[c] = max(GRID, key=lambda t: (round(macro_f1(g, [cut(S[q["id"]][c], t) for q in dq]), 6), -abs(t - .25))) if dq else th_o3
    rows = {r["질의 ID"]: r for r in csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig"))}
    tc = Counter(v["type"] for v in prods.values())
    L = ["# T6 + 실제 제품 정보 (product_eval_t6.py)", "",
         f"- run `{a.run}` · 우선 표본 대상 {len(prods)}개의 수집 결과 (Claude 가 웹 검색으로 모음, 사람 확인 전) · 유형: " + ", ".join(f"{k} {v}" for k, v in tc.most_common()),
         f"- 쓴 정보: 제품 · 브랜드는 식별 확실도 {a.min_conf} 이상, 출시가 영상 뒤인 것은 뺌. 일반 종류는 이름에서 나온 속성만",
         f"- 질의: Dev {len(dq)} (θ) · Holdout {len(hq)} (채점, 거절을 모두 넣고 지지 · 조건부를 같은 수로 뽑은 표본이 섞여 있어 정답 분포가 전체와 다름)",
         f"- 제품 속성이 하나라도 있는 질의: Dev {sum(has[q['id']][0] for q in dq)} · Holdout {sum(has[q['id']][0] for q in hq)}. 없는 질의는 모든 조건이 O3",
         "- θ (Dev 우선 표본에서 고름): " + " · ".join(f"{c} {th[c]}" for c in CONDS) + f". O3 θ 고정 결과 = 표의 '(θ {th_o3})' 열",
         "- OR-* 는 정답 발화에서 온 상한이다 (비교용). 정답은 LLM 정답 (사람 확인 전)", ""]
    subsets = [("Holdout 우선 표본 전체", lambda q: True),
               ("제품 속성이 있는 질의", lambda q: has[q["id"]][0]),
               ("제품(브랜드+제품명)으로 식별된 질의", lambda q: has[q["id"]][0] and has[q["id"]][1] == "제품"),
               ("취향 축 속성이 있는 질의 (축 코드북만)", lambda q: has[q["id"]][2]),
               ("처음 보는 대상 · 제품 속성 있음", lambda q: has[q["id"]][0] and rows.get(q["id"], {}).get("처음 보는 대상") == "예")]
    for name, f in subsets:
        qs = [q for q in hq if f(q)]
        if not qs:
            continue
        g = [q["gold"] for q in qs]
        gc = Counter(g)
        rng = random.Random(0)
        ch = sorted(macro_f1(g, rng.choices(STANCES, weights=[gc[k] for k in STANCES], k=len(g))) for _ in range(1000))
        L += [f"## {name} (질의 {len(qs)}) · 정답 지지/조건부/거절 = {gc['지지']}/{gc['조건부']}/{gc['거절']}", "",
              f"우연 기준 (층화 무작위) macro-F1 = {sum(ch) / len(ch):.3f} [{ch[25]:.3f}, {ch[974]:.3f}]", "",
              f"| 조건 | macro-F1 | macro-F1 (θ {th_o3}) | Cohen κ | F1 지지 | F1 조건부 | F1 거절 | 예측 지지/조건부/거절 | AUC 거절 vs 비거절 (−U) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            U = [S[q["id"]][c] for q in qs]
            p = [cut(u, th[c]) for u in U]
            p0 = [cut(u, th_o3) for u in U]
            pc = Counter(p)
            a2 = auc([-u for u, x in zip(U, g) if x == "거절"], [-u for u, x in zip(U, g) if x != "거절"])
            L.append(f"| {c} | {macro_f1(g, p):.3f} | {macro_f1(g, p0):.3f} | {kappa(g, p):.3f} | {f1_of(g, p, '지지'):.3f} | {f1_of(g, p, '조건부'):.3f} | "
                     f"{f1_of(g, p, '거절'):.3f} | {pc['지지']}/{pc['조건부']}/{pc['거절']} | {a2:.3f} |" if a2 is not None else f"| {c} | – |")
        # 짝지은 부트스트랩
        L += ["", "| 비교 (macro-F1, Dev θ) | 차이 | 95% 구간 |", "|---|---|---|"]
        for A, B in [("PR-taste", "O3"), ("PR-pos", "O3"), ("PR-taste", "PR-pos"), ("PR-mix", "O3")]:
            pa = [cut(S[q["id"]][A], th[A]) for q in qs]
            pb = [cut(S[q["id"]][B], th[B]) for q in qs]
            rb, dd = random.Random(2), []
            for _ in range(2000):
                s = [rb.randrange(len(qs)) for _ in qs]
                gg = [g[i] for i in s]
                dd.append(macro_f1(gg, [pa[i] for i in s]) - macro_f1(gg, [pb[i] for i in s]))
            dd.sort()
            L.append(f"| {A} − {B} | {macro_f1(g, pa) - macro_f1(g, pb):+.3f} | [{dd[50]:+.3f}, {dd[1949]:+.3f}] |")
        L.append("")
    L += ["읽는 법: PR-pos 가 O3 보다 높으면 실제 제품 정보가 도움이 된다. PR-taste 가 PR-pos 보다 높아야 '사람 트윈'이 제품 정보 위에 더하는 몫이 있다.",
          "OR-* (상한) 과 PR-* 의 차이는 수집한 정보의 질(식별 · 공식 설명이 + 로 치우침 · 리뷰 부족)에서 온다."]
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("→", out)


if __name__ == "__main__":
    main()
