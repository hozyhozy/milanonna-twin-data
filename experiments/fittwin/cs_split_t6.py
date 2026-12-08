#!/usr/bin/env python3
"""T6 결과를 '상식으로 방향이 갈리는 질의'와 '안 갈리는 질의'로 나눠 보고 (12/08).

상식 판정: 사람 정보 없이 대상 이름·종류·분야만 보고 "그 분야 유튜버라면 보통 어느 입장인가"와
그 방향이 얼마나 뚜렷한가(뚜렷 / 약함 / 없음)를 Claude 서브에이전트가 판정 (run/commonsense/S_*.out.jsonl).
정답(Holdout)과 따로, 사람을 보지 않고 매겼다. 결과를 보기 전에 나눔 기준을 정했다.

나눔
  뚜렷        상식만으로 방향을 짐작할 수 있는 질의 (뒷광고 → 거절 같은 것). LLM 의 세상 지식이 유리한 곳
  약함·없음    상식으로는 갈리지 않는 질의 — 개인차가 드러나는 곳, 트윈의 진짜 시험대
조건: eval_t6 (MAJ·O1·O2-HB·O3) + baselines_t6 (B0-인구 전체, B1-RAG+분포 표본·④) + CS-상식 (상식 방향을 그대로 예측으로)

.venv-st/bin/python experiments/fittwin/cs_split_t6.py --run cc62
출력: run/commonsense_split_t6.md
"""
import argparse, csv, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_jsonl, STANCES  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    d = run_dir(a.run)
    rows = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows}
    stage = {r["질의 ID"]: r["본인 경험 단계"] for r in rows}

    # 상식 판정 → 질의
    iq = json.load(open(os.path.join(d, "commonsense", "item_queries.json"), encoding="utf-8"))
    cs = {}
    for f in sorted(glob.glob(os.path.join(d, "commonsense", "S_*.out.jsonl"))):
        for x in read_jsonl(f):
            for q in iq[str(x["i"])]:
                cs[q] = (x["direction"] if x["direction"] in STANCES else "조건부", x["clarity"])
    miss = [q for q in gold if q not in cs]

    preds = {}
    for x in read_jsonl(os.path.join(d, "predictions_t6.jsonl")):
        if x["cond"] in ("MAJ", "O1", "O2-HB", "O3"):
            preds.setdefault(x["cond"], []).append(x)
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        preds.setdefault(x["cond"], []).append(x)
    o3l = os.path.join(d, "predictions_t6_o3llm.jsonl")                             # O3→LLM (o3llm_stance_t6.py, B1 과 같은 688 질의)
    if os.path.exists(o3l):
        preds["O3→LLM"] = read_jsonl(o3l)
    # '없음' 의 방향 칸은 코더마다 기본값이 달랐다 (조건부 또는 지지) → 상식 방향이 없으면 다수 입장 '지지' 로 통일
    preds["CS-상식"] = [{"mention_id": q, "pred": cs[q][0] if cs[q][1] != "없음" else "지지", "confidence": "답"} for q in gold if q in cs]
    order = ["MAJ", "CS-상식", "B0-인구", "B1-RAG+분포", "O1", "O2-HB", "O3", "O3→LLM"]
    HY0 = "O3→LLM" if "O3→LLM" in preds else None

    def table(ids, title, hy=False):
        HY = HY0 if hy else None
        L = ["", f"## {title}", "", "정답 분포 (지지/조건부/거절): " + "/".join(str(sum(gold[i] == k for i in ids)) for k in STANCES), "",
             "| 조건 | n | macro-F1 | 정확도 | 거절 재현 | O3 − 이 조건 (95% 구간) |" + (" O3→LLM − 이 조건 |" if HY else ""),
             "|---|---|---|---|---|---|" + ("---|" if HY else "")]
        for c in order:
            rs = [x for x in preds.get(c, []) if x["mention_id"] in ids]
            if not rs or (c == "O3→LLM" and not HY):
                continue
            s = summarize(rs, gold)
            rj = [x for x in rs if gold[x["mention_id"]] == "거절"]
            rec = f"{sum(x['pred'] == '거절' for x in rj) / len(rj):.2f} ({len(rj)})" if rj else ""
            b = None if c == "O3" else paired_bootstrap(preds["O3"], rs, gold)
            bs = "" if b is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*b)
            h = ""
            if HY:
                hb = None if c == HY else paired_bootstrap(preds[HY], rs, gold)
                h = (" " + ("" if hb is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*hb)) + " |")
            L.append(f"| {c} | {s['n']} | {s['macro_f1_all']:.3f} | {s['acc_all']:.3f} | {rec} | {bs} |" + h)
        return L

    from collections import Counter
    cnt = Counter(v[1] for v in cs.values())
    L = ["# T6 — 상식으로 갈리는 질의 / 안 갈리는 질의 나눠 보기", "",
         f"- 질의 {len(gold)}개 · 상식 판정 {len(cs)}개 (빠짐 {len(miss)}) · 뚜렷 {cnt['뚜렷']} / 약함 {cnt['약함']} / 없음 {cnt['없음']}",
         "- 상식 판정: 사람 정보 없이 대상 이름·종류·분야만 보고 Claude 서브에이전트가 매김 (사람 확인 전). 정답도 LLM 정답(사람 확인 전)",
         "- CS-상식 = 상식 방향을 그대로 예측으로 쓴 조건 (사람을 전혀 보지 않음). 상식 방향이 '없음' 이면 다수 입장 지지로 (코더마다 기본값이 달라서 통일)",
         "- B1-RAG+분포 는 표본 620 + ④ 전수만 물었으므로 n 이 작다"]
    groups = [("뚜렷", {q for q, v in cs.items() if v[1] == "뚜렷"}),
              ("약함·없음 (상식으로 안 갈림 — 개인차 시험대)", {q for q, v in cs.items() if v[1] != "뚜렷"}),
              ("없음만", {q for q, v in cs.items() if v[1] == "없음"})]
    for name, ids in groups:
        L += table(ids, f"상식 {name} — 질의 {len(ids)}개")
    if HY0:                                                                         # 모든 LLM 조건을 같은 질의에서 (B1·O3→LLM 을 물은 688)
        L += ["", "# B1-RAG+분포 · O3→LLM 을 물은 질의만 (표본 620 + ④ 전수) — 모든 조건을 같은 질의에서",
              "", "O3→LLM = B0 소개 + 입장 분포 + O3 온톨로지 요약(π·m·β̂·n, U). B1-RAG+분포 와 다른 점은 '발언 발췌' 대신 '온톨로지 요약'"]
        asked = {x["mention_id"] for x in preds[HY0]}
        for name, ids in groups[:2]:
            L += table(ids & asked, f"상식 {name} × 물은 질의 — 질의 {len(ids & asked)}개", hy=True)
    s4 = {q for q in gold if stage[q] == "④"}
    for name, ids in groups[:2]:
        sub = ids & s4
        if sub:
            L += table(sub, f"④ 그 분야를 말한 적 없음 × 상식 {name} — 질의 {len(sub)}개", hy=True)   # ④ 는 O3→LLM 도 전수
    out = os.path.join(d, "commonsense_split_t6.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("→", out)


if __name__ == "__main__":
    main()
