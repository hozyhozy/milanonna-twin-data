#!/usr/bin/env python3
"""T5 입장 상자 구성 + 공리 검사 (설계 요구 MR1·MR2·MR4·MR7).

python3 experiments/fittwin/graph.py --run mock

입장 상자 = W3C n-ary 패턴 (확장 ASQP + V, 2026-12-03): 주체(holder)·대상(topic)·전체 찬반(polarity)은 정확히 하나,
속성 의견(opinions)은 0개 이상 — 의견마다 꼬리표·의견어·감성 하나, 속성 범주·방향 하나(T4), 결과 C는 0–1개(선택).
가치 V는 v3 부터 결과 안에 (사슬 C → V, 의견의 V 칸), 결과와 이어지지 않는 이유만 입장에 0–1개. 근거 발화(evidence)는 하나 이상. 상자는 사람마다 따로, 속성 범주·Schwartz 가치는 공유한다.

공리 (닫힌 세계: 빠진 것도 위반)
  N1 상자는 holder·topic·polarity를 정확히 하나씩 가진다 (polarity ∈ 찬성/조건부/반대)
  N2 의견마다 감성은 긍정/부정/중립 중 하나, C는 0–1개. V가 있으면 Schwartz 칸 1–2개와 효과 '지킴/해침' 하나
  N3 근거 발화가 하나 이상이고, 모두 holder 본인의 발화다 (MR4)
  N4 근거 발화는 모두 Train 기간이다 (MR7)
  N5 (보고) 구절이 원문에 그대로 있다 — 모델이 구절을 지어냈는지
  N6 결과(C) 꼬리표에 Schwartz 가치 이름을 그대로 쓰지 않는다
  N7 (보고) A·C 클래스가 2명 이상 공유인지 — 1명뿐이면 '대기'로 본인 점수에만 쓰임 (promote.py 를 돌린 경우만)
  N8 (보고) 결과(C) 꼬리표에 평가어(좋다·아쉽다·불편 …)가 들어가지 않는다 — 평가는 찬반 칸의 몫
  N9 (보고) 특징(A) 꼬리표에 평가어·취향어가 들어가지 않는다 — A는 대상의 성질
  N10 (보고) 한 상자의 A 꼬리표와 C 꼬리표가 같지 않다
  N11 A 속성 범주가 있으면 방향(+1/−1)도 하나 있다 — 반대말은 같은 범주의 방향으로 (codebook·assign)
  N12 (보고) A 꼬리표가 코드북 범주에 배정되지 않았다 (대기열 queue.csv)
  N13 트리거·의견어 구절은 원문의 부분 문자열이다 (복사 제약 — 추출 때 가장 가까운 원문 조각으로 고친 뒤에도 안 맞는 것)
  N14 (보고, v3) 가치(V)의 정리된 말이 결과(C) 꼬리표를 되풀이하지 않는다 ("날씬해 보이는 것" 같은 경우 — 가치 자리에 결과를 적음)
  N15 (보고, v3) 결과(C) 꼬리표가 결과 코드북 범주에 배정되지 않았다 (대기열 queue_c.csv)
  N16 (보고, v3) 가치 이름이 Schwartz 19칸 밖이다 (예전 10칸 이름이면 호환표로 나눠 담아 계산)
  N17 (보고, v3 사슬) 결과(C) 없이 가치가 붙은 의견 — 사슬은 A → C → V 순서여야 한다 (HVM 에서는 쓰지 않음)

중간 발표판(T1–T6): 상자에 도메인·종류(대상 계층)와 A 속성 범주·방향(assign.json)을 붙인다.
build() 는 eval_t6.py 가 Holdout 정답 입장을 같은 형식으로 만들 때도 쓴다 (관계도 graph.json 에는 Train만).

출력: graph.json, boxes.csv, check.md
"""
import argparse, os
from collections import Counter
from ftcommon import run_dir, read_jsonl, read_json, write_json, write_csv, split_for, POL2STANCE, STANCE_SCORE
from common import SCHWARTZ                                        # 기존 파일럿의 Schwartz 10칸 (이름 → 정의) — N6 검사에 함께 씀
from ftcommon import SCHWARTZ19                                    # v3: 19칸

POLS = set(POL2STANCE)                                             # 찬성 / 조건부 / 반대
EVAL_WORDS = ["좋", "나쁘", "별로", "아쉽", "불편", "괜찮", "만족", "마음에 들", "취향", "싫", "최고", "고민"]   # N8·N9 평가어


def load_maps(d):
    """run 폴더의 클래스(promote.py, 선택)와 속성 범주 배정(assign.py) — 없으면 None.
    v3: 결과 범주 배정(assign_c.json)이 있으면 amap["c_map"] 에 넣어 함께 돌려준다 (build 가 씀)."""
    cp, ap_, cc = os.path.join(d, "classes.json"), os.path.join(d, "assign.json"), os.path.join(d, "assign_c.json")
    amap = read_json(ap_) if os.path.exists(ap_) else None
    if amap is not None and os.path.exists(cc):
        amap["c_map"] = read_json(cc).get("map", {})                # 결과 꼬리표 → {cat, dir}
    return (read_json(cp) if os.path.exists(cp) else None), amap


SENT = {"긍정": 1, "부정": -1, "중립": 0}


def opinions_of(s, dom, am, t2c, cm=None):
    """입장 → 속성 의견 목록 (확장 ASQP). 예전 스키마(attribute 하나)는 의견 하나로, 감성은 전체 찬반에서."""
    raw = s.get("opinions")
    if raw is None:                                                 # 예전 스키마 호환
        a, c = s.get("attribute"), s.get("consequence")
        raw = [{**a, "sentiment": {"찬성": "긍정", "반대": "부정"}.get(s.get("polarity"), "중립"), "consequence": c}] if a else []
    out = []
    for o in raw:
        asg = am.get(dom, {}).get(o["tag"], {})                    # 이 꼬리표의 속성 범주·방향 (T4)
        c = o.get("consequence")
        csg = (cm or {}).get(c["tag"], {}) if c else {}             # v3: 결과 꼬리표의 결과 범주·방향 (T4-C)
        cv = (c or {}).get("value") or {}                           # v3 사슬: 이 결과가 왜 중요한가 (C → V)
        out.append({"tag": o["tag"], "phrase": o.get("phrase"), "grounded": o.get("grounded"),
                    "sentiment": SENT.get(o.get("sentiment"), 0),   # +1 / 0 / −1 (Layer 3 의 본인 평가)
                    "cat": asg.get("cat"), "dir": asg.get("dir") or 0,
                    "A": t2c["A"].get(o["tag"]),                    # 2명 승격 클래스 (비교 조건용)
                    "C_tag": c["tag"] if c else None, "C_phrase": c and c.get("phrase"),
                    "C_cat": csg.get("cat"), "C_dir": csg.get("dir") or 0,   # 결과 범주 + 방향 (Layer 1 S_C, Layer 2 A·C)
                    "V": [x for x in cv.get("schwartz") or [] if x != "해당 없음"],  # 사슬 가치 (HVM 의 C → V 연결)
                    "V_words": cv.get("words"), "V_effect": cv.get("effect"), "V_evidence": cv.get("evidence"),
                    "V_phrase": cv.get("phrase"), "V_grounded": cv.get("grounded")})
    return out


def build(recs, classes=None, amap=None, prefix="ST"):
    """추출 결과 + (클래스) + (속성 범주 배정) → 입장 상자 목록."""
    t2c = classes["tag2class"] if classes else {"A": {}, "C": {}}   # 꼬리표 → 클래스 ID (promote.py, 비교용)
    am = (amap or {}).get("map", {})                                # 도메인 → 꼬리표 → {cat, dir}
    cm = (amap or {}).get("c_map", {})                              # v3: 결과 꼬리표 → {cat, dir}
    boxes = []
    for r in recs:
        for s in r["ext"]["stances"]:
            a, c, v = s.get("attribute"), s.get("consequence"), s.get("value")
            pol = s.get("polarity")
            dom = s.get("domain", "기타")
            ops = opinions_of(s, dom, am, t2c, cm)
            asg = {"cat": ops[0]["cat"], "dir": ops[0]["dir"]} if ops else {}   # 첫 의견 (예전 칸 호환)
            chain_v = [o for o in ops if o["V"]]                     # v3: 결과 안의 가치 (사슬)
            box_v = list(dict.fromkeys([x for x in (v["schwartz"] if v else []) if x != "해당 없음"]
                                       + [x for o in chain_v for x in o["V"]]))     # 상자 가치 = 입장 가치 + 사슬 가치 (S_V 가 씀)
            ev_v = (v.get("evidence") if v else None) or (
                "직접 진술" if any(o["V_evidence"] == "직접 진술" for o in chain_v) else "추론" if chain_v else None)
            boxes.append({
                "id": f"{prefix}-{len(boxes) + 1:05d}",            # 상자 ID (겹치지 않게 일련번호)
                "holder": r["person"], "topic": s["topic"], "category": s.get("category", "기타"),
                "domain": dom, "kind": s.get("kind") or s["topic"],    # 대상 계층: 대상 → 종류 → 분야
                "A_cat": asg.get("cat"), "A_dir": asg.get("dir") or 0, # 속성 범주 + 방향 (계산에 쓰는 것)
                "question": r.get("question"), "split": r.get("split", "Train"),
                "polarity": pol,
                "score": STANCE_SCORE.get(POL2STANCE.get(pol, ""), None),   # +1 / 0 / −1 (Layer 3에서 씀)
                "A": t2c["A"].get(a["tag"]) if a else None, "A_tag": a["tag"] if a else None,
                "C": t2c["C"].get(c["tag"]) if c else None, "C_tag": c["tag"] if c else None,
                "V": box_v,                                         # Schwartz 칸 (공유 클래스) — 입장 가치 + 사슬 가치
                "V_stance": [x for x in (v["schwartz"] if v else []) if x != "해당 없음"],   # 결과와 이어지지 않는 입장 가치만
                "V_words": (v["words"] if v else None) or (chain_v[0]["V_words"] if chain_v else None),
                "V_effect": (v.get("effect") if v else None) or (chain_v[0]["V_effect"] if chain_v else None),
                "V_evidence": ev_v,                                 # 직접 진술 / 추론 (추론은 S_V에서 0.5배)
                "opinions": ops, "trigger": s.get("trigger") or s.get("topic_phrase"),
                "evidence": [r["utt_id"]], "date": r["date"],
                "phrases": {"topic": s.get("topic_phrase"), "A": a and a.get("phrase"), "C": c and c.get("phrase"),
                            "V": v and v.get("phrase")},
                "grounded": {"topic": s.get("topic_grounded"), "A": a and a.get("grounded"),
                             "C": c and c.get("grounded"), "V": v and v.get("grounded")},
                "copy_ok": [x for x in [s.get("trigger_grounded")] + [o.get("grounded") for o in ops] if x is not None],
            })
    return boxes


def check(boxes, utt_owner, utt_split, classes=None):
    """공리 위반 목록 [(공리, 상자 ID, 설명)]."""
    V = []
    status = {c["id"]: c["status"] for k in ("A", "C") for c in classes[k]} if classes else {}
    for b in boxes:
        if not b["holder"] or not b["topic"] or b["polarity"] not in POLS:
            V.append(("N1", b["id"], f"holder/topic/polarity 누락 또는 목록 밖 ({b['polarity']})"))
        if b.get("V_stance") is not None and b["V_stance"] and not (1 <= len(b["V_stance"]) <= 2):
            V.append(("N2", b["id"], f"Schwartz 칸 {len(b['V_stance'])}개"))
        if b["V_words"] and b["V_effect"] not in ("지킴", "해침"):
            V.append(("N2", b["id"], f"가치 효과 '{b['V_effect']}'"))
        if not b["evidence"]:
            V.append(("N3", b["id"], "근거 발화 없음"))
        for u in b["evidence"]:
            if utt_owner.get(u) != b["holder"]:
                V.append(("N3", b["id"], f"근거 {u}가 본인 발화가 아님"))
            if utt_split.get(u) != "Train":
                V.append(("N4", b["id"], f"근거 {u}가 Train 밖 ({utt_split.get(u)})"))
        for k, ok in b["grounded"].items():
            if ok is False:
                V.append(("N5", b["id"], f"{k} 구절이 원문과 다름"))
        for o in b.get("opinions") or []:                            # 의견마다
            if o.get("V") and not (1 <= len(o["V"]) <= 2):           # v3 사슬 가치도 칸 1–2개, 효과 하나
                V.append(("N2", b["id"], f"사슬 가치 Schwartz 칸 {len(o['V'])}개"))
            if o.get("V") and o.get("V_effect") not in ("지킴", "해침"):
                V.append(("N2", b["id"], f"사슬 가치 효과 '{o.get('V_effect')}'"))
            if o.get("V") and not o["C_tag"]:
                V.append(("N17", b["id"], f"결과 없이 사슬 가치: {o['tag']}"))
            if o["sentiment"] not in (1, 0, -1):
                V.append(("N2", b["id"], f"감성 값 {o['sentiment']}"))
            if o["C_tag"] and any(name in o["C_tag"] for name in SCHWARTZ):
                V.append(("N6", b["id"], f"C 꼬리표에 가치 이름: {o['C_tag']}"))
            if o.get("A") and status.get(o["A"]) == "대기":
                V.append(("N7", b["id"], f"A {o['A']}는 1명만 씀 (대기)"))
            if o["C_tag"] and any(w in o["C_tag"] for w in EVAL_WORDS):
                V.append(("N8", b["id"], f"C 꼬리표에 평가어: {o['C_tag']}"))
            if any(w in o["tag"] for w in EVAL_WORDS):
                V.append(("N9", b["id"], f"A 꼬리표에 평가·취향어: {o['tag']}"))
            if o["C_tag"] and o["tag"].strip() == o["C_tag"].strip():
                V.append(("N10", b["id"], f"A와 C가 같은 꼬리표: {o['tag']}"))
            if o["cat"] and o["dir"] not in (1, -1):
                V.append(("N11", b["id"], f"범주 {o['cat']}에 방향 없음"))
            if not o["cat"]:
                V.append(("N12", b["id"], f"A 꼬리표 미배정 (대기열): {o['tag']}"))
            if o["C_tag"] and not o.get("C_cat"):
                V.append(("N15", b["id"], f"C 꼬리표 미배정 (대기열): {o['C_tag']}"))
            vw = o.get("V_words") or b.get("V_words")               # 사슬 가치가 있으면 그것과 비교
            if o["C_tag"] and vw and (o["C_tag"].replace(" ", "")[:4] in vw.replace(" ", "")
                                      or vw.replace(" ", "")[:4] in o["C_tag"].replace(" ", "")):
                V.append(("N14", b["id"], f"V 말이 C를 되풀이: V '{vw}' / C '{o['C_tag']}'"))
        for x in b["V"]:
            if x not in SCHWARTZ19:
                V.append(("N16", b["id"], f"19칸 밖 가치 이름: {x}"))
        if any(ok is False for ok in b.get("copy_ok", [])):
            V.append(("N13", b["id"], "트리거·의견어 구절이 원문에 없음"))
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    a = ap.parse_args()
    d = run_dir(a.run)
    recs = [r for r in read_jsonl(os.path.join(d, "extract.jsonl")) if split_for(r) == "Train"]   # 관계도는 Train만 (MR7)
    classes, amap = load_maps(d)
    if amap is None:
        print("주의: assign.json 이 없어 속성 범주 없이 상자를 만듭니다 (codebook.py → assign.py 먼저).")
    boxes = build(recs, classes, amap)
    owner = {r["utt_id"]: r["person"] for r in recs}               # 발화 → 말한 사람
    splits = {r["utt_id"]: split_for(r) for r in recs}             # 발화 → 구간
    viol = check(boxes, owner, splits, classes)
    persons = sorted({b["holder"] for b in boxes})
    write_json(os.path.join(d, "graph.json"), {"persons": persons, "boxes": boxes})
    write_csv(os.path.join(d, "boxes.csv"),
              ["상자", "사람", "대상", "종류", "도메인", "전체 찬반", "트리거", "속성 의견 (범주 방향 · 감성 · 꼬리표 · C)", "V(Schwartz)", "V 효과", "V 근거", "근거 발화"],
              [[b["id"], b["holder"], b["topic"], b["kind"], b["domain"], b["polarity"], b.get("trigger") or "",
                " | ".join(f"{o['cat'] or '미배정'}{({1: '+', -1: '−'}.get(o['dir'], ''))} · {({1: '긍정', -1: '부정', 0: '중립'}[o['sentiment']])}"
                           f" · {o['tag']}" + (f" · C {o['C_tag']} ({o.get('C_cat') or '미배정'}{({1: '+', -1: '−'}.get(o.get('C_dir'), ''))})"
                                               if o['C_tag'] else "") + (f" → V {', '.join(o['V'])}" if o.get('V') else "")
                           for o in b["opinions"]),
                ", ".join(b["V"]), b["V_effect"], b["V_evidence"], ", ".join(b["evidence"])] for b in boxes])
    cnt = Counter(v[0] for v in viol)
    hard = {k: n for k, n in cnt.items() if k in ("N1", "N2", "N3", "N4", "N6", "N11", "N13")}   # 반드시 0이어야 하는 공리
    lines = ["# 공리 검사", "", f"사람 {len(persons)} · 상자 {len(boxes)}", "", "| 공리 | 위반 수 |", "|---|---|"]
    lines += [f"| {k} | {cnt.get(k, 0)} |" for k in ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13",
                                                    "N14", "N15", "N16", "N17"]]
    lines += ["", "## 위반 예 (공리별 최대 5개)", ""]
    for k in sorted(cnt):
        lines += [f"- {k} {bid}: {msg}" for kk, bid, msg in viol if kk == k][:5]
    open(os.path.join(d, "check.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"상자 {len(boxes)} (사람 {len(persons)}) · 필수 공리 위반 {sum(hard.values())} · 보고 항목 "
          + ", ".join(f"{k} {cnt.get(k, 0)}" for k in ["N5", "N8", "N9", "N10", "N12", "N14", "N15", "N16", "N17"]))


if __name__ == "__main__":
    main()
