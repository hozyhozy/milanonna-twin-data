#!/usr/bin/env python3
"""축 방식 무료 진단 (12/07) — 지금 A 범주의 양 끝이 '평가'인가 '사실'인가, 사실 축에서 사람마다 취향이 갈리는가.

.venv-st/bin/python experiments/fittwin/axis_diag_t6.py --run as5

왜
  - 제품에는 사실(어느 끝인가)만, 평가(좋다/싫다)는 사람 쪽에만 두는 '축 방식'으로 바꾸려 한다.
  - 지금 코드북의 양 끝이 평가라면 방향(dir)과 감성(sentiment)이 거의 같아진다 → e = sentiment × dir 가 거의 +1 → β̂ 가 모두 + .
  - 양 끝이 사실이라면 방향과 감성이 따로 놀 수 있다 (꾸덕해서 좋다 / 꾸덕해서 싫다) → 사람 사이 차이가 β̂ 에 남는다.
무엇을 세나 (graph.json 의 Train 의견, 뷰티 · 패션만, API 없음)
  ① 범주마다: 의견 수, '− 끝' 의견 비율, 감성과 방향이 어긋난 비율 (둘 다 0 이 아닌 의견 중 sentiment ≠ dir)
  ② 사람마다 e = sentiment × dir 평균 (의견 3개 이상): 평균이 음수인 사람(− 끝을 좋아하는 사람)이 있는가
  ③ 양 끝 정의 판단(AXIS_KIND): Claude 가 코드북 정의를 읽고 붙인 것 (사람 확인 전)
     축 방식 코드북(induce.py --axis, "axis": true)이면 대신 코드북의 kind(취향 / 품질, LLM 이 붙임)를 쓴다.
출력: axis_diag_t6.md (새 파일. 있으면 멈춤, --force) · 어긋난 의견 예시는 원문 구절이라 로컬 run 폴더에만 둔다.
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir  # noqa: E402

# Claude 판단 (코드북 + 쪽 / − 쪽 정의만 보고, 사람 확인 전)
#   사실   = 양 끝이 사실이고 한 가지 성질 (예: 향 강함 ↔ 약함)
#   모음   = 양 끝이 사실이지만 여러 성질을 한데 모음 ("특정한 성질을 지님" ↔ "반대 성질") — 축 하나로 볼 수 없음
#   정도   = 양 끝이 정도 차이 (많이 ↔ 적게). 정의에 평가가 조금 섞였지만 취향이 갈릴 수 있음
#   섞임   = "좋거나 특정 성질을 지님" 처럼 평가와 사실이 한 끝에 같이 있음
#   평가   = 양 끝이 좋음 ↔ 나쁨
AXIS_KIND = {
    "D02-01": "모음", "D02-02": "평가", "D02-03": "평가", "D02-04": "평가", "D02-05": "정도", "D02-06": "정도",
    "D02-07": "평가", "D02-08": "사실", "D02-09": "모음", "D02-10": "평가", "D02-11": "평가", "D02-12": "평가",
    "D02-13": "평가", "D02-14": "평가", "D02-15": "평가",
    "D01-01": "평가", "D01-02": "섞임", "D01-03": "섞임", "D01-04": "섞임", "D01-05": "평가", "D01-06": "섞임",
    "D01-07": "평가", "D01-08": "평가", "D01-09": "정도", "D01-10": "평가", "D01-11": "평가", "D01-12": "평가",
    "D01-13": "평가", "D01-14": "평가", "D01-15": "평가",
}
ORDER = ["사실", "모음", "정도", "섞임", "평가", "취향", "품질"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--min-n", type=int, default=3, help="사람별 평균을 낼 최소 의견 수")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = run_dir(a.run)
    out = os.path.join(d, "axis_diag_t6.md")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    cats_of = lambda dom: cb["domains"][dom]["categories"] if isinstance(cb["domains"][dom], dict) else cb["domains"][dom]
    kind_of = {c["id"]: c.get("kind", "?") for dom in ("뷰티", "패션") for c in cats_of(dom)} if cb.get("axis") else AXIS_KIND
    name = {c["id"]: (dom, c["name"], c.get("plus", ""), c.get("minus", ""))
            for dom in ("뷰티", "패션") for c in cats_of(dom)}
    boxes = json.load(open(os.path.join(d, "graph.json"), encoding="utf-8"))["boxes"]
    ops = [(b["holder"], o) for b in boxes if b["domain"] in ("뷰티", "패션")
           for o in b.get("opinions") or [] if o.get("cat") in name]
    by = defaultdict(list)
    for p, o in ops:
        by[o["cat"]].append((p, o))
    rows, ex = [], defaultdict(list)
    for c, lst in by.items():
        sd = [(o["sentiment"], o["dir"]) for _, o in lst if o.get("sentiment") and o.get("dir")]
        mis = [o for _, o in lst if o.get("sentiment") and o.get("dir") and o["sentiment"] != o["dir"]]
        neg_end = sum(1 for _, o in lst if o.get("dir") == -1)
        pe = defaultdict(list)
        for p, o in lst:
            if o.get("sentiment") is not None and o.get("dir") is not None:
                pe[p].append(o["sentiment"] * o["dir"])
        pm = {p: sum(v) / len(v) for p, v in pe.items() if len(v) >= a.min_n}
        rows.append(dict(c=c, kind=kind_of.get(c, "?"), n=len(lst), neg=neg_end / len(lst),
                         sd=len(sd), mis=len(mis) / len(sd) if sd else None, pm=pm))
        ex[c] = mis
    rows.sort(key=lambda r: (ORDER.index(r["kind"]) if r["kind"] in ORDER else 9, -r["n"]))
    allsd = [(o["sentiment"], o["dir"]) for _, o in ops if o.get("sentiment") and o.get("dir")]
    L = ["# 축 방식 무료 진단 (axis_diag_t6.py)", "",
         f"- run `{a.run}` · Train 의견 중 뷰티 · 패션 A 범주가 붙은 것 {len(ops)}개. API 없음.",
         "- **어긋남** = 감성과 방향이 둘 다 0 이 아닌 의견 중 감성 ≠ 방향인 비율. 양 끝이 평가면 0 에 가깝고, 사실이면 커질 수 있다.",
         "- **사람별 e** = 그 범주에서 그 사람 의견의 감성 × 방향 평균 (의견 "
         f"{a.min_n}개 이상). 음수면 그 사람은 '− 끝'을 좋아한다는 뜻.",
         ("- **양 끝 판단** = 축 방식 코드북의 kind (취향 · 품질, 귀납 때 LLM 이 붙임, 사람 확인 전)." if cb.get("axis") else
          "- **양 끝 판단**은 Claude 가 코드북 정의만 보고 붙였다 (사람 확인 전). 사실 · 모음 · 정도 · 섞임 · 평가 (스크립트 머리말 참고)."),
         "",
         f"전체: 어긋남 {sum(s != d_ for s, d_ in allsd)}/{len(allsd)} = {sum(s != d_ for s, d_ in allsd) / len(allsd):.1%}", "",
         "## 양 끝 판단별 요약", "", "| 양 끝 | 범주 수 | 의견 수 | 어긋남 | − 끝 의견 비율 | e 평균이 음수인 사람·범주 / 전체 |", "|---|---|---|---|---|---|"]
    for k in ORDER:
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        n = sum(r["n"] for r in rs)
        sd = sum(r["sd"] for r in rs)
        mis = sum((r["mis"] or 0) * r["sd"] for r in rs)
        neg = sum(r["neg"] * r["n"] for r in rs)
        pmn = sum(1 for r in rs for v in r["pm"].values() if v < 0)
        pmt = sum(len(r["pm"]) for r in rs)
        L.append(f"| {k} | {len(rs)} | {n} | {mis / sd:.1%} | {neg / n:.1%} | {pmn}/{pmt} |")
    L += ["", "## 범주별", "", "| 범주 | 이름 | 양 끝 | + 끝 / − 끝 (코드북) | 의견 | 어긋남 | − 끝 비율 | 사람별 e (P: 평균) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dom, nm, pl, mi = name[r["c"]]
        pm = " · ".join(f"{p} {v:+.2f}" for p, v in sorted(r["pm"].items()))
        mis = f"{r['mis']:.1%}" if r["mis"] is not None else "–"
        L.append(f"| {r['c']} | {nm} | {r['kind']} | {pl} / {mi} | {r['n']} | {mis} | {r['neg']:.1%} | {pm} |")
    L += ["", "## 어긋난 의견 예시 (범주마다 최대 6개, 꼬리표 · 감성 · 방향)", ""]
    for r in rows:
        if r["kind"] in ("사실", "모음", "정도", "취향") and ex[r["c"]]:
            L.append(f"**{r['c']} {name[r['c']][1]}** ({r['kind']})")
            for o in ex[r["c"]][:6]:
                L.append(f"- {o.get('tag')} · 감성 {o['sentiment']:+d} · 방향 {o['dir']:+d}")
            L.append("")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("→", out)


if __name__ == "__main__":
    main()
