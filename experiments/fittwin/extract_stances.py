#!/usr/bin/env python3
"""T1 입장 추출 + T2 A·C·V 분해 (설계 요구 MR1·MR2·MR4·MR7).

python3 experiments/fittwin/extract_stances.py --run mock            # run 안의 모의 자료 또는 data/influencers
python3 experiments/fittwin/extract_stances.py --run real --data data/influencers --limit 50
python3 experiments/fittwin/extract_stances.py --run mid --data data/influencers --split Holdout   # 평가용 정답 입장 (관계도에는 안 들어감)

규칙 (덱 Figure 2 Rules 칸)
  - 협찬 표시 규칙: sponsored=true 발화는 본인 판단이 아니므로 뽑지 않는다 (MR7 오염 통제).
  - 시점 규칙: Train 구간 발화만 관계도에 들어간다 (MR7). --split Holdout 은 T6 평가의 정답 입장을 따로 뽑을 때만 쓰고,
    결과는 extract_holdout.jsonl 에 따로 저장한다 (graph.py 는 이 파일을 읽지 않음).
  - 질문–답 경계: 인터뷰면 질문을 함께 주고, 혼잣말 영상이면 '질문 없음'으로 준다.
  - 스키마: A·C·V v2 (2026-12-04). 입장(대상·종류·분야·전체 찬반·트리거) 아래 속성 의견 여러 개
    (A 꼬리표·의견어·감성 + C 결과: 원문 단서가 있을 때 LLM이 추론해서 씀), 가치 V 0–1개(Schwartz 19칸).
    A 의 속성 범주·방향은 T4(assign.py), C 의 결과 범주·방향은 T4-C(assign.py --slot C)에서 붙는다.
  - 원문 복사 제약: 트리거·의견어·C·V 구절은 원문에 그대로 있어야 한다. 없으면 가장 가까운 원문 조각으로 고치고,
    그래도 안 맞으면 grounded=false (공리 N13).

출력: runs/fittwin/<run>/extract.jsonl, tags.json  (--split Dev 면 extract_dev.jsonl, Holdout 이면 extract_holdout.jsonl)
"""
import argparse, os, json
from ftcommon import (data_dir, load_corpus, split_for, run_dir, read_jsonl, write_json, read_json, get_llm, is_mock,
                      parse_json, CATEGORIES, DOMAINS, SCHWARTZ19)
import difflib
from common import TagBook, POLARITY, EVIDENCE                     # 기존 ontology/common.py (꼬리표 목록) — 가치는 19칸(ftcommon)

NO_QUESTION = "(질문 없음 — 영상에서 본인이 스스로 한 말)"            # 혼잣말 영상의 질문 자리


# ---------------- 추출 스키마: A·C·V v2 (2026-12-04) ----------------
# ASQP(Zhang et al., 2021)의 (속성 범주, 속성어, 의견어, 감성)을 참고해, 수단–목적 사슬(Gutman, 1982)의 세 칸으로 나눈다.
#   A 특성: "이 대상은 어떤 것인가?" → 대상의 성질 (꼬리표 + 의견어 원문 + 감성). 속성 범주·방향은 T4(assign.py)에서 붙는다.
#   C 결과: "그 성질이 왜 중요한가, 쓰면 무엇이 생기나?" → LLM이 추론해서 쓴다. 단, 원문에 단서 구절이 있을 때만 (없으면 null).
#           결과 범주·방향은 T4-C(assign.py --slot C)에서 붙는다.
#   V 가치: "그 결과가 왜 중요한가?" → Schwartz 19개 (Schwartz et al., 2012). 이유를 말했을 때(또는 단서가 분명할 때)만.
# 12/04 결정: 협찬 영상은 수집 단계에서 빼므로 '본인 / 추천 대상' 구분은 두지 않는다.
# 모든 구절은 원문 그대로 복사해야 한다 (복사 제약, 공리 N13). 못 맞추면 가장 가까운 원문 조각으로 고친다.
SYSTEM = """너는 소비자 발화에서 수단–목적 사슬(속성 A → 결과 C → 가치 V)을 뽑는 코더다. 분류가 아니라 분해다.
한 답에서 입장이 여러 개, 한 입장에서 속성 의견이 여러 개 나올 수 있다.
결과(C)는 원문 단서를 근거로 추론해서 쓴다. 단서가 없으면 지어내지 않고 null로 둔다.
가치(V)는 본인이 이유를 말했을 때만 쓰고, 맞는 칸이 없으면 억지로 고르지 않는다.
구절은 원문 그대로 복사한다. 반드시 JSON 하나로만 답한다. 답은 자동 자막이라 틀린 단어·끊긴 말이 섞여 있다."""

USER = """[질문]
{question}

[답]
{answer}

[분야 목록] {domains}

[Schwartz 19개 가치 — 이름: 정의]
{schwartz}

[지금까지 쓴 꼬리표 — 같은 뜻이면 이 말을 그대로 쓰고, 없을 때만 새로 만든다]
{tags}

세 칸은 각각 다음 질문에 대한 답이다.
- A 특성: "이 대상은 어떤 것인가?" → 대상이 가진 성질
- C 결과: "그 성질이 왜 중요한가? 그래서 쓰는 사람에게 무엇이 생기나?" → 써서 몸·생활에 생기는 일
- V 가치: "그 결과가 왜 중요한가?" → Schwartz 가치

규칙
1. stances: 답에서 무엇에 대해 찬성·반대하는지가 드러나는 입장마다 하나. 없으면 빈 목록.
   - topic(대상): 입장의 대상. 짧은 명사구. 예: 파스텔 섀도우, 레티놀 세럼
   - kind(종류): 대상보다 한 단계 일반적인 종류, 2–6자 명사. 예: 섀도우, 세럼, 니트
     "제품", "콘텐츠", "쇼핑", "브랜드", "구매"처럼 어느 분야에나 붙는 말은 종류로 쓰지 않는다.
   - domain(분야): 분야 목록에서 하나. 그 대상을 쓰는 맥락으로 고른다.
   - polarity: 대상 전체에 대한 입장 — 찬성 | 반대 | 조건부
   - trigger: 그 입장을 드러낸 원문 구절
   - evidence_polarity: 직접 진술 | 관찰 | 추론

2. opinions: 대상의 성질에 대한 의견마다 하나 (0개 이상). 성질 하나 = 의견 하나.
   - tag (A 특성 꼬리표): 대상의 성질. 10자 안팎. "~다"로 끝낸다. 예: 자극이 적다, 부피가 있어 보인다
     평가어(좋다, 별로다)만으로 쓰지 않는다. "컬러는 좋아요" → "컬러가 예쁘다"
     본인의 취향, 사용 방법, 본인 성격은 A가 아니다. 써 봐야 알 수 있는 몸·생활의 변화는 A가 아니라 C다.
   - phrase: A의 원문 구절을 그대로 복사
   - sentiment: 본인이 그 성질을 좋게 보나 — 긍정 | 부정 | 중립
   - consequence (C 결과): 그 성질 때문에 쓰는 사람에게 생기는 일을 네가 추론해서 쓴다. {{"tag": 결과 꼬리표, "phrase": 단서 구절}} 또는 null
     원문에 단서 구절이 있을 때만 쓴다. 단서 = 그 성질이 왜 중요한지, 쓰면 어떻게 되는지를 알려 주는 원문 구절.
     단서가 없으면 null이다. 일반 상식만으로 결과를 지어내지 않는다. phrase에는 단서 구절을 원문 그대로 복사한다.
     꼬리표는 결과 상태로 쓴다: "~된다 / ~하다 / ~해 보인다". 목적("~를 위해")으로 쓰지 않는다.
     A 바로 위 한 단계의 결과만 쓴다. 예: 고보습 → "피부 수분이 유지된다" (O) / "자신감이 생긴다" (X, 너무 멀다)
     평가어(좋다, 아쉽다, 불편하다, 괜찮다, 만족스럽다, 마음에 든다)와 가치 이름을 쓰지 않는다.

3. A와 C의 경계
   - 제품을 보거나 성분·스펙만으로 알 수 있는 성질 → A
   - 써서 내 피부·몸·생활에 생기는 일 → C
     예: 지속력이 좋다(A) → 수정 화장을 덜 한다(C) / 자극이 적다(A) → 매일 써도 피부에 부담이 없다(C)
         고보습 성분이 들었다(A) → 피부 수분이 유지된다(C) / 부피가 있어 보인다(A) → 뚱뚱해 보인다(C)
   - 같은 말을 A와 C에 모두 쓰지 않는다.

4. value (V 가치): {{"words": 정리된 말, "schwartz": [19개 중 1개, 꼭 필요할 때만 2개], "effect": "지킴" | "해침", "phrase": 원문 구절}} 또는 null
   - 본인이 그 결과가 왜 중요한지(자기 삶에서 무엇을 지키거나 이루려는지) 말했을 때 쓴다 → evidence_value "직접 진술"
   - 직접 말하지 않았어도 원문에 분명한 단서가 있으면 쓸 수 있다 → evidence_value "추론"
   - 원하는 결과만 말한 경우("날씬해 보이고 싶을 때")는 이유가 아니다 → value null
   - 19개 정의에 맞는 칸이 없으면 억지로 고르지 않는다 → value null
   - words에는 가치 수준의 말을 쓴다. C 꼬리표를 다시 쓰지 않는다.
   - effect: 대상이 그 가치를 지키는지 해치는지.
   - "안전–개인"은 사람이 자기 생활의 안전을 중요하게 여기는 가치다. 제품에 자극이 없다는 성질(A)이나
     트러블이 덜 난다는 결과(C)를 그대로 안전–개인으로 옮기지 않는다.

5. 모든 phrase · trigger는 [답]에 실제로 있는 문자열을 그대로 복사한다.

예시 (답 → 출력)
(1) 결과의 단서가 있음: "저자극 데일리 사용 추천드렸고 아침 저녁 편하게 쓸 수 있는 그런 템입니다"
{{"stances": [{{"topic": "레티놀 세럼", "kind": "세럼", "domain": "뷰티", "polarity": "찬성", "trigger": "추천드렸고", "evidence_polarity": "직접 진술",
  "opinions": [{{"tag": "자극이 적다", "phrase": "저자극", "sentiment": "긍정",
                "consequence": {{"tag": "매일 써도 피부에 부담이 없다", "phrase": "아침 저녁 편하게 쓸 수 있는"}}}}],
  "value": null, "evidence_value": null}}]}}
(2) 결과는 있지만 가치의 이유가 없음 — 가치를 억지로 고르지 않는다: "보송보송하고 부피 있는 니트는 입으면 85키로처럼 보여요 그래서 안 입어요"
{{"stances": [{{"topic": "부피 있는 니트", "kind": "니트", "domain": "패션", "polarity": "반대", "trigger": "그래서 안 입어요", "evidence_polarity": "직접 진술",
  "opinions": [{{"tag": "부피가 있어 보인다", "phrase": "보송보송하고 부피 있는", "sentiment": "부정",
                "consequence": {{"tag": "뚱뚱해 보인다", "phrase": "입으면 85키로처럼 보여요"}}}}],
  "value": null, "evidence_value": null}}]}}
(3) 결과가 A처럼 들림 — C로 보낸다: "안료로 티타늄 디옥사이드를 사용했기 때문에 피부가 안색이 좀 맑아진 느낌은 좀 있어요"
{{"stances": [{{"topic": "수용성 선크림", "kind": "선크림", "domain": "뷰티", "polarity": "찬성", "trigger": "맑아진 느낌은 좀 있어요", "evidence_polarity": "직접 진술",
  "opinions": [{{"tag": "톤업 안료가 들었다", "phrase": "안료로 티타늄 디옥사이드를 사용했기 때문에", "sentiment": "긍정",
                "consequence": {{"tag": "안색이 맑아 보인다", "phrase": "피부가 안색이 좀 맑아진 느낌"}}}}],
  "value": null, "evidence_value": null}}]}}
(4) 결과의 단서가 없음 — C는 null: "컬러는 좋아요 1호는 좀 밝은 감이 있지만"
{{"stances": [{{"topic": "멀티 컨투어 스틱", "kind": "컨투어", "domain": "뷰티", "polarity": "찬성", "trigger": "컬러는 좋아요", "evidence_polarity": "직접 진술",
  "opinions": [{{"tag": "컬러가 예쁘다", "phrase": "컬러는 좋아요", "sentiment": "긍정", "consequence": null}},
               {{"tag": "1호가 밝은 편이다", "phrase": "1호는 좀 밝은 감이 있지만", "sentiment": "중립", "consequence": null}}],
  "value": null, "evidence_value": null}}]}}
(5) 가치까지 말함 (설명용 문장): "커버력 좋은 컨실러는 꼭 발라요. 다크서클이 가려지니까요. 남들한테 피곤해 보인다는 말 듣는 게 싫거든요"
{{"stances": [{{"topic": "커버력 좋은 컨실러", "kind": "컨실러", "domain": "뷰티", "polarity": "찬성", "trigger": "꼭 발라요", "evidence_polarity": "직접 진술",
  "opinions": [{{"tag": "커버력이 좋다", "phrase": "커버력 좋은", "sentiment": "긍정",
                "consequence": {{"tag": "다크서클이 가려진다", "phrase": "다크서클이 가려지니까요"}}}}],
  "value": {{"words": "남에게 피곤해 보이지 않기", "schwartz": ["체면"], "effect": "지킴", "phrase": "남들한테 피곤해 보인다는 말 듣는 게 싫거든요"}},
  "evidence_value": "직접 진술"}}]}}

JSON 형식:
{{"stances": [{{"topic": "...", "kind": "...", "domain": "...", "polarity": "...", "trigger": "...", "evidence_polarity": "...",
  "opinions": [{{"tag": "...", "phrase": "...", "sentiment": "...", "consequence": {{"tag": "...", "phrase": "..."}} 또는 null}}],
  "value": {{"words": "...", "schwartz": ["..."], "effect": "...", "phrase": "..."}} 또는 null,
  "evidence_value": "직접 진술" | "추론" | null}}]}}"""

SENT = {"긍정": 1, "부정": -1, "중립": 0}                              # 감성 → 점수


def ground(p, text):
    """구절을 원문에 맞춘다 (복사 제약). → (구절, 원문에 있나). 그대로 없으면 가장 긴 공통 조각이
    구절 길이의 60% 이상일 때 그 원문 조각으로 바꾼다."""
    p = (p or "").strip()
    if not p:
        return "", None
    if p in text:
        return p, True
    m = difflib.SequenceMatcher(None, text, p, autojunk=False).find_longest_match(0, len(text), 0, len(p))
    if m.size >= max(3, 0.6 * len(p)):
        return text[m.a:m.a + m.size].strip(), True                # 원문 조각으로 고침
    return p, False                                                 # 못 맞춤 → N13 위반으로 셈


def clean_asqp(raw, text):
    """LLM 원응답 → 정리된 추출 (구절은 원문에 맞춤). 예전 칸(attribute·consequence)도 첫 의견으로 채운다 (T7 판 호환)."""
    out = {"situation": "기타", "stances": [], "episodes": [], "trait_cues": [], "style": "", "schema": "acv2"}
    for s in (raw or {}).get("stances") or []:
        if not isinstance(s, dict) or not s.get("topic"):
            continue
        dom = s.get("domain") or s.get("category")
        dom = dom if dom in DOMAINS else "기타"
        trig, trig_ok = ground(s.get("trigger") or s.get("topic_phrase"), text)
        ops = []
        for o in s.get("opinions") or []:
            if not isinstance(o, dict) or not o.get("tag"):
                continue
            ph, ok = ground(o.get("phrase"), text)
            c = o.get("consequence")
            if isinstance(c, dict) and c.get("tag") and not (c.get("phrase") or "").strip():
                c = None                                           # v2: 단서 구절이 없는 결과는 지어낸 것으로 보고 버림
            cph, cok = ground(c.get("phrase"), text) if isinstance(c, dict) and c.get("tag") else ("", None)
            ops.append({"tag": str(o["tag"]).strip(), "phrase": ph, "grounded": ok,
                        "sentiment": o.get("sentiment") if o.get("sentiment") in SENT else "중립",
                        "consequence": {"tag": str(c["tag"]).strip(), "phrase": cph, "grounded": cok}
                        if isinstance(c, dict) and c.get("tag") else None})
        v = s.get("value")
        sch = (v.get("schwartz") or []) if isinstance(v, dict) else []
        sch = [sch] if isinstance(sch, str) else list(sch)
        sch = [x for x in sch if x in SCHWARTZ19][:2]               # v2: 19칸 밖 이름(예전 10칸·지어낸 이름)은 버림
        if isinstance(v, dict) and v.get("words") and sch:          # 맞는 칸이 하나도 없으면 가치 없음으로
            vph, vok = ground(v.get("phrase"), text)
            ev_v = s.get("evidence_value")
            value = {"words": str(v["words"]).strip(), "schwartz": sch, "effect": v.get("effect"), "phrase": vph,
                     "grounded": vok, "evidence": ev_v if ev_v in EVIDENCE else "추론"}
        else:
            value = None
        ev_p = s.get("evidence_polarity")
        first = ops[0] if ops else None
        out["stances"].append({
            "topic": str(s["topic"]).strip(), "domain": dom, "kind": str(s.get("kind") or s["topic"]).strip(),
            "category": dom if dom in CATEGORIES else "기타",
            "polarity": s.get("polarity") if s.get("polarity") in POLARITY else None,
            "evidence": ev_p if ev_p in EVIDENCE else "추론",
            "trigger": trig, "trigger_grounded": trig_ok, "topic_phrase": trig, "topic_grounded": trig_ok,
            "opinions": ops, "value": value,
            "attribute": {k: first[k] for k in ("tag", "phrase", "grounded")} if first else None,   # 호환: 첫 의견
            "consequence": first["consequence"] if first else None})
    return out


def grow_asqp(tb, ext):
    """새 꼬리표 여부를 표시하고 목록에 넣는다 (의견 A, 결과 C, 가치 V)."""
    for s in ext["stances"]:
        for o in s.get("opinions") or []:
            o["new"] = tb.is_new("A", o["tag"]); tb.add("A", o["tag"])
            if o.get("consequence"):
                tb.add("C", o["consequence"]["tag"])
        if s.get("value"):
            tb.add("V", s["value"]["words"])


def gold_to_asqp(g):
    """모의 자료의 정답 구조(A 하나) → 확장 ASQP 원응답 형식."""
    out = []
    for s in (g or {}).get("stances") or []:
        a = s.get("attribute")
        sent = {"찬성": "긍정", "반대": "부정"}.get(s.get("polarity"), "중립")
        out.append({**s, "domain": s.get("category"), "trigger": s.get("topic_phrase") or s.get("topic"),
                    "opinions": [{"tag": a["tag"], "phrase": a.get("phrase"), "sentiment": sent,
                                  "consequence": s.get("consequence")}] if a else []})
    return {"stances": out}


def extract_one(llm, u, tb):
    """발화 하나 → 정리된 추출 결과 (확장 ASQP + V)."""
    question = u.get("question") or NO_QUESTION                    # 질문–답 경계
    if llm is None:                                                 # 모의 모드: 모의 자료의 정답 구조를 그대로
        raw = gold_to_asqp(u.get("_gold"))
        meta = {"model": "mock"}
    else:
        sch = "\n".join(f"- {k}: {v}" for k, v in SCHWARTZ19.items())   # 19칸 (맞는 칸이 없으면 value 를 null 로)
        text, meta = llm.chat(system=SYSTEM, user=USER.format(question=question, answer=u["text"], domains=" | ".join(DOMAINS),
                                                              schwartz=sch, tags=tb.prompt_block()),
                              temperature=0, max_tokens=2000, seed=0, json_mode=True)   # 온도 0: 같은 입력이면 같은 추출
        raw = parse_json(text)
    return clean_asqp(raw, u["text"]), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="", help="자료 폴더 (없으면 run 안의 모의 자료 → data/influencers)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N발화만 (0=전체)")
    ap.add_argument("--split", default="Train", choices=["Train", "Dev", "Holdout"],
                    help="Train = 관계도용 (기본) / Dev = T6 파라미터 조정용 (extract_dev.jsonl) / Holdout = T6 평가 정답 입장용 (extract_holdout.jsonl)")
    ap.add_argument("--persons", default="", help="이 사람들만 (쉼표, 예: P01,P02). 비우면 전체")
    a = ap.parse_args()
    d = run_dir(a.run)
    persons, utts, _, _ = load_corpus(data_dir(a.run, a.data))

    only = {p.strip() for p in a.persons.split(",") if p.strip()}     # 사람 거르기 (중간 발표: P01·P02)
    keep, skipped = [], {"협찬": 0, "구간 밖": 0}
    for u in utts:
        if only and u["person"] not in only:                        # 고른 사람만
            continue
        if u.get("sponsored"):                                      # 협찬 표시 규칙
            skipped["협찬"] += 1
            continue
        if split_for(u) != a.split:                                 # 시점 규칙 (MR7): 요청한 구간만
            skipped["구간 밖"] += 1
            continue
        keep.append(u)
    keep.sort(key=lambda u: (u["person"], u["date"], u["utt_id"]))  # 사람 → 날짜 → 발화 순 (재현 가능)
    if a.limit:
        keep = keep[:a.limit]

    train = a.split == "Train"
    out_p = os.path.join(d, {"Train": "extract.jsonl", "Dev": "extract_dev.jsonl", "Holdout": "extract_holdout.jsonl"}[a.split])
    done = {r["utt_id"]: r for r in read_jsonl(out_p)}              # 이어서 실행
    tb = TagBook()                                                  # 꼬리표 목록: 읽어 나가며 자람 (사람 구분 없이 공유)
    if not train and os.path.exists(os.path.join(d, "tags.json")):  # Dev·Holdout: Train 꼬리표 목록에서 시작 (같은 말을 쓰게)
        tb.tags = {k: dict(v) for k, v in read_json(os.path.join(d, "tags.json")).items()}
    for r in done.values():
        grow_asqp(tb, r["ext"])                                     # 이미 뽑은 꼬리표 복원
    llm = get_llm("tagger")
    with open(out_p, "a", encoding="utf-8") as f:
        for i, u in enumerate(keep):
            if u["utt_id"] in done:
                continue
            ext, meta = extract_one(llm, u, tb)
            grow_asqp(tb, ext)                                      # 새 꼬리표면 목록에 추가
            rec = {"utt_id": u["utt_id"], "person": u["person"], "video_id": u["video_id"], "date": u["date"],
                   "split": a.split, "question": u.get("question"), "text": u["text"], "ext": ext, "model": meta.get("model")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if not is_mock() and (i + 1) % 10 == 0:
                print(f"[{i + 1}/{len(keep)}] {u['utt_id']}")
    if train:                                                       # Dev·Holdout 꼬리표는 Train 목록에 섞지 않음
        write_json(os.path.join(d, "tags.json"), tb.dump())
    n = len(read_jsonl(out_p))
    print(f"추출 완료({a.split}): {n}발화 (제외 — 협찬 {skipped['협찬']}, 구간 밖 {skipped['구간 밖']}) → {out_p}")


if __name__ == "__main__":
    main()
