#!/usr/bin/env python3
"""T5 입장 상자 구성 + 공리 검사 (설계 요구 MR1·MR2·MR4·MR7).

python3 experiments/fittwin/graph.py --run mock

입장 상자 = W3C n-ary 패턴: 주체(holder)·대상(topic)·찬반(polarity)은 정확히 하나,
특징 A·결과 C·가치 V는 0개 또는 1개, 근거 발화(evidence)는 하나 이상. 상자는 사람마다 따로,
A·C 클래스와 Schwartz 가치는 사람들이 공유한다 (덱 Figure 4).

공리 (닫힌 세계: 빠진 것도 위반)
  N1 상자는 holder·topic·polarity를 정확히 하나씩 가진다 (polarity ∈ 찬성/조건부/반대)
  N2 A·C는 0–1개, V의 Schwartz 칸은 1–2개 (V가 있으면 효과 '지킴/해침'도 하나)
  N3 근거 발화가 하나 이상이고, 모두 holder 본인의 발화다 (MR4)
  N4 근거 발화는 모두 Train 기간이다 (MR7)
  N5 (보고) 구절이 원문에 그대로 있다 — 모델이 구절을 지어냈는지
  N6 결과(C) 꼬리표에 Schwartz 가치 이름을 그대로 쓰지 않는다
  N7 (보고) A·C 클래스가 2명 이상 공유인지 — 1명뿐이면 '대기'로 본인 점수에만 쓰임

출력: graph.json, boxes.csv, check.md
"""
import argparse, os
from collections import Counter
from ftcommon import run_dir, read_jsonl, read_json, write_json, write_csv, split_of, POL2STANCE, STANCE_SCORE
from common import SCHWARTZ                                        # 기존 파일럿의 Schwartz 10칸 (이름 → 정의)

POLS = set(POL2STANCE)                                             # 찬성 / 조건부 / 반대


def build(recs, classes):
    """추출 결과 + 클래스 → 입장 상자 목록."""
    t2c = classes["tag2class"]                                     # 꼬리표 → 클래스 ID
    boxes = []
    for r in recs:
        for s in r["ext"]["stances"]:
            a, c, v = s.get("attribute"), s.get("consequence"), s.get("value")
            pol = s.get("polarity")
            boxes.append({
                "id": f"ST-{len(boxes) + 1:05d}",                  # 상자 ID (겹치지 않게 일련번호)
                "holder": r["person"], "topic": s["topic"], "category": s.get("category", "기타"),
                "polarity": pol,
                "score": STANCE_SCORE.get(POL2STANCE.get(pol, ""), None),   # +1 / 0 / −1 (Layer 3에서 씀)
                "A": t2c["A"].get(a["tag"]) if a else None, "A_tag": a["tag"] if a else None,
                "C": t2c["C"].get(c["tag"]) if c else None, "C_tag": c["tag"] if c else None,
                "V": [x for x in (v["schwartz"] if v else []) if x != "해당 없음"],   # Schwartz 칸 (공유 클래스)
                "V_words": v["words"] if v else None, "V_effect": v.get("effect") if v else None,
                "V_evidence": v.get("evidence") if v else None,    # 직접 진술 / 추론 (추론은 S_V에서 0.5배)
                "evidence": [r["utt_id"]], "date": r["date"],
                "phrases": {"topic": s.get("topic_phrase"), "A": a and a.get("phrase"), "C": c and c.get("phrase"),
                            "V": v and v.get("phrase")},
                "grounded": {"topic": s.get("topic_grounded"), "A": a and a.get("grounded"),
                             "C": c and c.get("grounded"), "V": v and v.get("grounded")},
            })
    return boxes


def check(boxes, utt_owner, utt_date, classes):
    """공리 위반 목록 [(공리, 상자 ID, 설명)]."""
    V = []
    status = {c["id"]: c["status"] for k in ("A", "C") for c in classes[k]}
    for b in boxes:
        if not b["holder"] or not b["topic"] or b["polarity"] not in POLS:
            V.append(("N1", b["id"], f"holder/topic/polarity 누락 또는 목록 밖 ({b['polarity']})"))
        if b["V_words"] and not (1 <= len(b["V"]) <= 2):
            V.append(("N2", b["id"], f"Schwartz 칸 {len(b['V'])}개"))
        if b["V_words"] and b["V_effect"] not in ("지킴", "해침"):
            V.append(("N2", b["id"], f"가치 효과 '{b['V_effect']}'"))
        if not b["evidence"]:
            V.append(("N3", b["id"], "근거 발화 없음"))
        for u in b["evidence"]:
            if utt_owner.get(u) != b["holder"]:
                V.append(("N3", b["id"], f"근거 {u}가 본인 발화가 아님"))
            if split_of(utt_date.get(u, "9999")) != "Train":
                V.append(("N4", b["id"], f"근거 {u}가 Train 밖 ({utt_date.get(u)})"))
        for k, ok in b["grounded"].items():
            if ok is False:
                V.append(("N5", b["id"], f"{k} 구절이 원문과 다름"))
        if b["C_tag"] and any(name in b["C_tag"] for name in SCHWARTZ):
            V.append(("N6", b["id"], f"C 꼬리표에 가치 이름: {b['C_tag']}"))
        for k in ("A", "C"):
            if b[k] and status.get(b[k]) == "대기":
                V.append(("N7", b["id"], f"{k} {b[k]}는 1명만 씀 (대기)"))
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    a = ap.parse_args()
    d = run_dir(a.run)
    recs = read_jsonl(os.path.join(d, "extract.jsonl"))
    classes = read_json(os.path.join(d, "classes.json"))
    boxes = build(recs, classes)
    owner = {r["utt_id"]: r["person"] for r in recs}               # 발화 → 말한 사람
    dates = {r["utt_id"]: r["date"] for r in recs}                 # 발화 → 날짜
    viol = check(boxes, owner, dates, classes)
    persons = sorted({b["holder"] for b in boxes})
    write_json(os.path.join(d, "graph.json"), {"persons": persons, "boxes": boxes})
    write_csv(os.path.join(d, "boxes.csv"),
              ["상자", "사람", "대상", "범주", "찬반", "A 클래스", "A 꼬리표", "C 클래스", "C 꼬리표", "V(Schwartz)", "V 효과", "V 근거", "근거 발화"],
              [[b["id"], b["holder"], b["topic"], b["category"], b["polarity"], b["A"], b["A_tag"], b["C"], b["C_tag"],
                ", ".join(b["V"]), b["V_effect"], b["V_evidence"], ", ".join(b["evidence"])] for b in boxes])
    cnt = Counter(v[0] for v in viol)
    hard = {k: n for k, n in cnt.items() if k in ("N1", "N2", "N3", "N4", "N6")}   # 반드시 0이어야 하는 공리
    lines = ["# 공리 검사", "", f"사람 {len(persons)} · 상자 {len(boxes)}", "", "| 공리 | 위반 수 |", "|---|---|"]
    lines += [f"| {k} | {cnt.get(k, 0)} |" for k in ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]]
    lines += ["", "## 위반 예 (공리별 최대 5개)", ""]
    for k in sorted(cnt):
        lines += [f"- {k} {bid}: {msg}" for kk, bid, msg in viol if kk == k][:5]
    open(os.path.join(d, "check.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"상자 {len(boxes)} (사람 {len(persons)}) · 필수 공리 위반 {sum(hard.values())} · 보고 항목 N5 {cnt.get('N5', 0)}, N7 {cnt.get('N7', 0)}")


if __name__ == "__main__":
    main()
