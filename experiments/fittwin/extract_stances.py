#!/usr/bin/env python3
"""T1 입장 추출 + T2 A·C·V 분해 (설계 요구 MR1·MR2·MR4·MR7).

python3 experiments/fittwin/extract_stances.py --run mock            # run 안의 모의 자료 또는 data/influencers
python3 experiments/fittwin/extract_stances.py --run real --data data/influencers --limit 50
python3 experiments/fittwin/extract_stances.py --run mid --data data/influencers --split Holdout   # 평가용 정답 입장 (관계도에는 안 들어감)
python3 experiments/fittwin/extract_stances.py --run mid --context 1 --layers staged             # 앞뒤 맥락 + 층별 추출

규칙 (덱 Figure 2 Rules 칸)
  - 협찬 표시 규칙: sponsored=true 발화는 본인 판단이 아니므로 뽑지 않는다 (MR7 오염 통제).
  - 시점 규칙: Train 구간 발화만 관계도에 들어간다 (MR7). --split Holdout 은 T6 평가의 정답 입장을 따로 뽑을 때만 쓰고,
    결과는 extract_holdout.jsonl 에 따로 저장한다 (graph.py 는 이 파일을 읽지 않음).
  - 질문–답 경계: 인터뷰면 질문을 함께 주고, 혼잣말 영상이면 '질문 없음'으로 준다.
  - 스키마: A·C·V v3 사슬 (2026-12-06). 입장(대상·종류·분야·전체 찬반·트리거) 아래 속성 의견 여러 개
    (A 꼬리표·의견어·감성 + C 결과: 원문 단서가 있을 때 LLM이 추론해서 씀 + 그 결과의 가치 V: 이유를 말했을 때, Schwartz 19칸).
    결과와 이어지지 않는 이유만 입장의 가치 칸에 둔다. 사슬 A → C → V 로 함의 행렬·HVM 을 만든다 (hvm.py).
  - 선택: --context 1 (앞뒤 구간을 맥락으로), --layers staged (A·C·V 를 따로 세 번 묻기). 2×2×2 시험은 factorial_t6.py.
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


# ---------------- 추출 스키마: A·C·V v3 사슬 (2026-12-06) ----------------
# ASQP(Zhang et al., 2021)의 (속성 범주, 속성어, 의견어, 감성)을 참고해, 수단–목적 사슬(Gutman, 1982)의 세 칸으로 나눈다.
#   A 특성: "이 대상은 어떤 것인가?" → 대상의 성질 (꼬리표 + 의견어 원문 + 감성). 속성 범주·방향은 T4(assign.py)에서 붙는다.
#   C 결과: "그 성질이 쓰는 사람에게 주는 혜택이나 경험은?" → LLM이 추론해서 쓴다. 단, 원문에 단서 구절이 있을 때만 (없으면 null).
#     v4 (12/06): C = 고객이 지각하는 혜택·경험 (Boughanmi et al., 2025). 기능 혜택과 정서·경험 혜택을 모두 넣고
#     consequence.type 으로 나눈다 (Olson & Reynolds, 1983 의 기능적·심리사회적 결과). v3 의 "A 바로 위 한 단계만" 규칙은 뺐다.
#   V 가치: "그 결과가 왜 중요한가?" → Schwartz 19개 (Schwartz et al., 2012).
# v3 (12/06, HVM): 가치를 그 결과 안에 적는다 (consequence.value) → A → C → V 사슬 하나하나가 남아 함의 행렬·HVM 을 만들 수 있다
#   (Reynolds & Gutman, 1988). 어느 결과와도 이어지지 않는 이유만 입장의 value 에 적는다.
# 선택 (Boughanmi et al., 2025 의 검증 설계를 따름):
#   --context 1 : 앞뒤 구간을 '맥락으로만' 함께 준다. 입장·A 구절은 [답]에서, C·V 단서는 앞뒤 구간에서도 복사할 수 있다.
#   --layers staged : A → C → V 를 따로 세 번 묻는다 (층끼리 서로 끌려가지 않게). 기본은 joint (한 번에).
# 모든 구절은 원문 그대로 복사해야 한다 (복사 제약, 공리 N13). 못 맞추면 가장 가까운 원문 조각으로 고친다.
SCHEMA = "acv4"
SYSTEM = """너는 소비자 발화에서 수단–목적 사슬(속성 A → 결과 C → 가치 V)을 뽑는 코더다. 분류가 아니라 분해다.
한 답에서 입장이 여러 개, 한 입장에서 속성 의견이 여러 개 나올 수 있다.
결과(C)는 그 성질이 쓰는 사람에게 주는 혜택이나 경험이다 (몸·생활의 변화, 느끼는 감정·경험). 원문 단서를 근거로 추론해서 쓰고, 단서가 없으면 지어내지 않고 null로 둔다.
가치(V)는 본인이 이유를 말했을 때만 쓰고, 맞는 칸이 없으면 억지로 고르지 않는다.
구절은 원문 그대로 복사한다. 반드시 JSON 하나로만 답한다. 답은 자동 자막이라 틀린 단어·끊긴 말이 섞여 있다."""

HEAD = """[질문]
{question}

{before}[답]
{answer}
{after}
"""
CTX_RULE = """맥락 규칙: [앞 구간]·[뒤 구간]은 맥락으로만 본다. 입장·트리거·A 구절은 [답]에서만 뽑는다.
결과(C)·가치(V)의 단서 구절이 [답]에 없고 앞뒤 구간에만 있으면, 그 구절을 앞뒤 구간에서 그대로 복사해도 된다.

"""
LISTS = """[분야 목록] {domains}

[지금까지 쓴 꼬리표 — 같은 뜻이면 이 말을 그대로 쓰고, 없을 때만 새로 만든다]
{tags}

"""
LIST_V = """[Schwartz 19개 가치 — 이름: 정의]
{schwartz}

"""
THREE = """세 칸은 각각 다음 질문에 대한 답이다.
- A 특성: "이 대상은 어떤 것인가?" → 대상이 가진 성질
- C 결과: "그 성질이 쓰는 사람에게 무엇을 주나?" → 써서 얻는 혜택이나 경험 (몸·생활에 생기는 일, 느끼는 감정·경험)
- V 가치: "그 결과가 왜 중요한가?" → Schwartz 가치

"""
R_STANCE = """1. stances: 답에서 무엇에 대해 찬성·반대하는지가 드러나는 입장마다 하나. 없으면 빈 목록.
   - topic(대상): 입장의 대상. 짧은 명사구. 예: 파스텔 섀도우, 레티놀 세럼
   - kind(종류): 대상보다 한 단계 일반적인 종류, 2–6자 명사. 예: 섀도우, 세럼, 니트
     "제품", "콘텐츠", "쇼핑", "브랜드", "구매"처럼 어느 분야에나 붙는 말은 종류로 쓰지 않는다.
   - domain(분야): 분야 목록에서 하나. 그 대상을 쓰는 맥락으로 고른다.
   - polarity: 대상 전체에 대한 입장 — 찬성 | 반대 | 조건부
   - trigger: 그 입장을 드러낸 원문 구절
   - evidence_polarity: 직접 진술 | 관찰 | 추론
"""
R_A = """2. opinions: 대상의 성질에 대한 의견마다 하나 (0개 이상). 성질 하나 = 의견 하나.
   - tag (A 특성 꼬리표): 대상의 성질. 10자 안팎. "~다"로 끝낸다. 예: 자극이 적다, 부피가 있어 보인다
     평가어(좋다, 별로다)만으로 쓰지 않는다. "컬러는 좋아요" → "컬러가 예쁘다"
     본인의 취향, 사용 방법, 본인 성격은 A가 아니다. 써 봐야 알 수 있는 몸·생활의 변화나 쓰면서 느끼는 감정·경험은 A가 아니라 C다.
   - phrase: A의 원문 구절을 그대로 복사
   - sentiment: 본인이 그 성질을 좋게 보나 — 긍정 | 부정 | 중립
"""
R_C = """3. consequence (C 결과): 그 성질이 쓰는 사람에게 주는 혜택이나 경험을 네가 추론해서 쓴다. {"tag": 결과 꼬리표, "type": "기능" | "정서·경험", "phrase": 단서 구절} 또는 null
   - 결과 = 그 성질 덕분에(또는 때문에) 쓰는 사람이 얻거나 겪는 것. 좋은 쪽도 나쁜 쪽도 쓴다. 두 종류가 있다.
     기능: 몸·피부·생활에 생기는 일. 예: 피부 수분이 유지된다, 수정 화장을 덜 한다, 뚱뚱해 보인다
     정서·경험: 쓰면서 느끼는 감정이나 겪는 경험. 예: 기분이 좋아진다, 안심하고 쓸 수 있다, 대접받는 느낌이 든다, 자신감이 생긴다, 쓰는 재미가 있다
   - 원문에 단서 구절이 있을 때만 쓴다. 단서 = 그 성질이 쓰는 사람에게 무엇을 주는지, 쓰면 어떻게 되는지를 알려 주는 원문 구절.
   - 단서가 없으면 null이다. 일반 상식만으로 결과를 지어내지 않는다. phrase에는 단서 구절을 원문 그대로 복사한다.
   - 단서가 가리키는 결과를 쓴다. 원문에 단서가 없는 더 먼 결과를 덧붙이지 않는다.
     예: 고보습 + "하루 종일 안 당겨요" → "피부 수분이 유지된다" (기능). 같은 말에 "자신감이 생긴다"를 붙이지 않는다 (단서 없음).
         은은한 향 + "바를 때마다 기분이 좋아져요" → "기분이 좋아진다" (정서·경험)
   - 꼬리표는 결과 상태로 쓴다: "~된다 / ~하다 / ~해 보인다 / ~한 느낌이 든다". 목적("~를 위해")으로 쓰지 않는다.
   - 대상에 대한 평가어(좋다, 별로다, 아쉽다, 괜찮다, 만족스럽다, 마음에 든다)만으로 쓰지 않는다. 그것은 혜택이 아니라 평가다.
     감정은 무엇을 느끼는지 구체적으로 쓴다: "기분이 좋아진다" (O) / "좋다" (X). 편하다·불편하다는 어디가 어떻게인지 함께 쓴다.
   - 가치 이름(Schwartz)을 쓰지 않는다.
   A와 C의 경계
   - 제품을 보거나 성분·스펙만으로 알 수 있는 성질 → A
   - 써서 내 피부·몸·생활에 생기는 일, 쓰면서 느끼는 감정·경험 → C
     예: 지속력이 좋다(A) → 수정 화장을 덜 한다(C) / 자극이 적다(A) → 매일 써도 피부에 부담이 없다(C)
         고보습 성분이 들었다(A) → 피부 수분이 유지된다(C) / 부피가 있어 보인다(A) → 뚱뚱해 보인다(C)
   - 같은 말을 A와 C에 모두 쓰지 않는다.
   C와 V의 경계
   - C: 이 대상을 써서 얻는 혜택·경험 (쓸 때 생기는 것)
   - V: 그 혜택이 본인에게 왜 중요한지 — 삶에서 오래 지키거나 이루려는 목표 (아래 4, Schwartz 19개)
     예: 자신감이 생긴다(C, 정서·경험) → 남 앞에서 당당하게 보이고 싶다(V, 본인이 이유를 말했을 때만)
"""
R_V = """4. 가치(V) — 사슬로 적는다 (A → C → V). 값: {"words": 정리된 말, "schwartz": [19개 중 1개, 꼭 필요할 때만 2개], "effect": "지킴" | "해침", "phrase": 원문 구절, "evidence": "직접 진술" | "추론"} 또는 null
   - consequence.value: 그 결과(C)가 본인에게 왜 중요한지 말했을 때, 그 결과 안에 쓴다.
   - 입장의 value: 이유가 어느 결과와도 이어지지 않고 대상 전체에 대한 것일 때만 쓴다. 같은 가치를 두 곳에 쓰지 않는다.
   - 본인이 이유(자기 삶에서 무엇을 지키거나 이루려는지)를 말했으면 evidence "직접 진술"
   - 직접 말하지 않았어도 원문에 분명한 단서가 있으면 쓸 수 있다 → evidence "추론"
   - 원하는 결과만 말한 경우("날씬해 보이고 싶을 때")는 이유가 아니다 → null
   - 19개 정의에 맞는 칸이 없으면 억지로 고르지 않는다 → null
   - words에는 가치 수준의 말을 쓴다. C 꼬리표를 다시 쓰지 않는다.
   - effect: 대상이 그 가치를 지키는지 해치는지.
   - "안전–개인"은 사람이 자기 생활의 안전을 중요하게 여기는 가치다. 제품에 자극이 없다는 성질(A)이나
     트러블이 덜 난다는 결과(C)를 그대로 안전–개인으로 옮기지 않는다.
"""
R_COPY = "5. 모든 phrase · trigger는 [답]에 실제로 있는 문자열을 그대로 복사한다 (맥락 규칙이 있으면 C·V 단서는 앞뒤 구간도 됨).\n\n"

# 예시 (설명, 답, 정답 입장). 한 번에 묻기(joint)와 층별로 묻기(staged)가 같은 예시를 칸만 골라 쓴다.
_SKIN = {"tag": "매일 써도 피부에 부담이 없다", "type": "기능", "phrase": "아침 저녁 편하게 쓸 수 있는"}
EXAMPLES = [
    ("결과의 단서가 있음", "저자극 데일리 사용 추천드렸고 아침 저녁 편하게 쓸 수 있는 그런 템입니다",
     [{"topic": "레티놀 세럼", "kind": "세럼", "domain": "뷰티", "polarity": "찬성", "trigger": "추천드렸고", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "자극이 적다", "phrase": "저자극", "sentiment": "긍정", "consequence": dict(_SKIN, value=None)}], "value": None}]),
    ("결과는 있지만 가치의 이유가 없음 — 가치를 억지로 고르지 않는다", "보송보송하고 부피 있는 니트는 입으면 85키로처럼 보여요 그래서 안 입어요",
     [{"topic": "부피 있는 니트", "kind": "니트", "domain": "패션", "polarity": "반대", "trigger": "그래서 안 입어요", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "부피가 있어 보인다", "phrase": "보송보송하고 부피 있는", "sentiment": "부정",
                     "consequence": {"tag": "뚱뚱해 보인다", "type": "기능", "phrase": "입으면 85키로처럼 보여요", "value": None}}], "value": None}]),
    ("결과가 A처럼 들림 — C로 보낸다", "안료로 티타늄 디옥사이드를 사용했기 때문에 피부가 안색이 좀 맑아진 느낌은 좀 있어요",
     [{"topic": "수용성 선크림", "kind": "선크림", "domain": "뷰티", "polarity": "찬성", "trigger": "맑아진 느낌은 좀 있어요", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "톤업 안료가 들었다", "phrase": "안료로 티타늄 디옥사이드를 사용했기 때문에", "sentiment": "긍정",
                     "consequence": {"tag": "안색이 맑아 보인다", "type": "기능", "phrase": "피부가 안색이 좀 맑아진 느낌", "value": None}}], "value": None}]),
    ("결과의 단서가 없음 — C는 null", "컬러는 좋아요 1호는 좀 밝은 감이 있지만",
     [{"topic": "멀티 컨투어 스틱", "kind": "컨투어", "domain": "뷰티", "polarity": "찬성", "trigger": "컬러는 좋아요", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "컬러가 예쁘다", "phrase": "컬러는 좋아요", "sentiment": "긍정", "consequence": None},
                    {"tag": "1호가 밝은 편이다", "phrase": "1호는 좀 밝은 감이 있지만", "sentiment": "중립", "consequence": None}], "value": None}]),
    ("정서·경험 혜택 — 감정도 결과(C)다", "이 바디로션은 향이 은은해서 바를 때마다 기분이 좋아져요",
     [{"topic": "은은한 향 바디로션", "kind": "바디로션", "domain": "뷰티", "polarity": "찬성", "trigger": "기분이 좋아져요", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "향이 은은하다", "phrase": "향이 은은해서", "sentiment": "긍정",
                     "consequence": {"tag": "기분이 좋아진다", "type": "정서·경험", "phrase": "바를 때마다 기분이 좋아져요", "value": None}}], "value": None}]),
    ("가치까지 말함 — 가치를 그 결과 안에 적는다 (사슬)", "커버력 좋은 컨실러는 꼭 발라요. 다크서클이 가려지니까요. 남들한테 피곤해 보인다는 말 듣는 게 싫거든요",
     [{"topic": "커버력 좋은 컨실러", "kind": "컨실러", "domain": "뷰티", "polarity": "찬성", "trigger": "꼭 발라요", "evidence_polarity": "직접 진술",
       "opinions": [{"tag": "커버력이 좋다", "phrase": "커버력 좋은", "sentiment": "긍정",
                     "consequence": {"tag": "다크서클이 가려진다", "type": "기능", "phrase": "다크서클이 가려지니까요",
                                     "value": {"words": "남에게 피곤해 보이지 않기", "schwartz": ["체면"], "effect": "지킴",
                                               "phrase": "남들한테 피곤해 보인다는 말 듣는 게 싫거든요", "evidence": "직접 진술"}}}],
       "value": None}]),
]


def _dump(x):
    return json.dumps(x, ensure_ascii=False)


def examples_joint():
    return "\n".join(f"({i}) {d}: \"{t}\"\n" + _dump({"stances": st}) for i, (d, t, st) in enumerate(EXAMPLES, 1))


def examples_a():
    """층별 1단계 예시: 입장 + A 만 (C·V 칸을 뺌)."""
    out = []
    for i, (d, t, st) in enumerate(EXAMPLES, 1):
        st2 = [{k: v for k, v in s.items() if k != "value"} | {"opinions": [{k: v for k, v in o.items() if k != "consequence"}
                                                                            for o in s["opinions"]]} for s in st]
        out.append(f"({i}) \"{t}\"\n" + _dump({"stances": st2}))
    return "\n".join(out)


def examples_c():
    """층별 2단계 예시: 번호 붙은 의견 → 결과."""
    out = []
    for i, (d, t, st) in enumerate(EXAMPLES, 1):
        ops = [(s, o) for s in st for o in s["opinions"]]
        lst = "\n".join(f"  {j}. [{s['topic']}] {o['tag']} — 구절: {o['phrase']}" for j, (s, o) in enumerate(ops, 1))
        ans = {"items": [{"no": j, "consequence": ({k: v for k, v in o["consequence"].items() if k != "value"}
                                                   if o.get("consequence") else None)} for j, (s, o) in enumerate(ops, 1)]}
        out.append(f"({i}) \"{t}\"\n{lst}\n" + _dump(ans))
    return "\n".join(out)


def examples_v():
    """층별 3단계 예시: 번호 붙은 결과·입장 → 가치."""
    out = []
    for i, (d, t, st) in enumerate(EXAMPLES, 1):
        cs = [(s, o) for s in st for o in s["opinions"] if o.get("consequence")]
        lst = "\n".join(f"  {j}. [{s['topic']} · {o['tag']}] → {o['consequence']['tag']} — 단서: {o['consequence']['phrase']}"
                        for j, (s, o) in enumerate(cs, 1))
        lst += "\n" + "\n".join(f"  S{k}. {s['topic']} ({s['polarity']})" for k, s in enumerate(st, 1))
        ans = {"items": [{"no": j, "value": o["consequence"].get("value")} for j, (s, o) in enumerate(cs, 1)],
               "stances": [{"no": f"S{k}", "value": s.get("value")} for k, s in enumerate(st, 1)]}
        out.append(f"({i}) \"{t}\"\n{lst}\n" + _dump(ans))
    return "\n".join(out)


FMT_JOINT = """JSON 형식:
{"stances": [{"topic": "...", "kind": "...", "domain": "...", "polarity": "...", "trigger": "...", "evidence_polarity": "...",
  "opinions": [{"tag": "...", "phrase": "...", "sentiment": "...",
                "consequence": {"tag": "...", "type": "기능 | 정서·경험", "phrase": "...", "value": 가치 또는 null} 또는 null}],
  "value": 가치 또는 null}]}"""
FMT_A = """JSON 형식:
{"stances": [{"topic": "...", "kind": "...", "domain": "...", "polarity": "...", "trigger": "...", "evidence_polarity": "...",
  "opinions": [{"tag": "...", "phrase": "...", "sentiment": "..."}]}]}"""
FMT_C = """JSON 형식: {"items": [{"no": 번호, "consequence": {"tag": "...", "type": "기능 | 정서·경험", "phrase": "..."} 또는 null}]}"""
FMT_V = """JSON 형식: {"items": [{"no": 번호, "value": 가치 또는 null}], "stances": [{"no": "S번호", "value": 가치 또는 null}]}"""


def prompt_joint(head, lists):
    """한 번에 묻기 (기본, v3 사슬)."""
    return (head + lists + THREE + "규칙\n" + R_STANCE + "\n" + R_A + "   - consequence: 아래 3의 결과 (consequence 안에 value 칸)\n\n"
            + R_C + "\n" + R_V + "\n" + R_COPY + "예시 (답 → 출력)\n" + examples_joint() + "\n\n" + FMT_JOINT)


def prompt_a(head, lists):
    """층별 1단계: 입장 + A 만."""
    return (head + lists + "이번에는 입장과 A 특성만 뽑는다. 결과(C)·가치(V)는 다음 단계에서 따로 묻는다.\n\n규칙\n"
            + R_STANCE + "\n" + R_A + "\n" + R_COPY + "예시 (답 → 출력)\n" + examples_a() + "\n\n" + FMT_A)


def prompt_c(head, ops_lines):
    """층별 2단계: 번호 붙은 A 의견마다 결과(C)."""
    return (head + "[A 특성 의견]\n" + ops_lines + "\n\n이번에는 위 A 의견마다 결과(C)만 적는다. 가치(V)는 다음 단계에서 묻는다.\n\n"
            + R_C + "\n" + R_COPY + "예시\n" + examples_c() + "\n\n" + FMT_C)


def prompt_v(head, lists_v, c_lines):
    """층별 3단계: 번호 붙은 결과(C)마다 가치, 그리고 입장마다 (결과와 이어지지 않는) 가치."""
    return (head + lists_v + "[결과(C)와 입장]\n" + c_lines + "\n\n이번에는 가치(V)만 적는다.\n\n" + R_V + "\n" + R_COPY
            + "예시\n" + examples_v() + "\n\n" + FMT_V)


C_TYPES = ("기능", "정서·경험")                                    # v4: 결과 유형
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


def clean_value(v, text, ctx="", default_ev="추론"):
    """가치 칸 하나 정리 → None 또는 {words, schwartz, effect, phrase, grounded, evidence, src}. 19칸 밖 이름은 버림."""
    if not isinstance(v, dict) or not v.get("words"):
        return None
    sch = v.get("schwartz") or []
    sch = [sch] if isinstance(sch, str) else list(sch)
    sch = [x for x in sch if x in SCHWARTZ19][:2]                   # 19칸 밖 이름(예전 10칸·지어낸 이름)은 버림
    if not sch:                                                     # 맞는 칸이 하나도 없으면 가치 없음
        return None
    ph, ok, src = ground_ctx(v.get("phrase"), text, ctx)
    ev = v.get("evidence")
    return {"words": str(v["words"]).strip(), "schwartz": sch, "effect": v.get("effect"), "phrase": ph,
            "grounded": ok, "evidence": ev if ev in EVIDENCE else default_ev, "src": src}


def ground_ctx(p, text, ctx=""):
    """C·V 단서 구절: [답]에서 먼저 찾고, 없으면 앞뒤 구간(맥락)에서 찾는다. → (구절, 원문에 있나, '답'|'맥락'|None)."""
    ph, ok = ground(p, text)
    if ok or not ctx or not ph:
        return ph, ok, ("답" if ok else None)
    ph2, ok2 = ground(p, ctx)
    return (ph2, True, "맥락") if ok2 else (ph, ok, None)


def clean_asqp(raw, text, ctx=""):
    """LLM 원응답 → 정리된 추출 (구절은 원문에 맞춤). v3: 결과 안의 가치(consequence.value)로 A → C → V 사슬을 남긴다.
    예전 칸(attribute·consequence)도 첫 의견으로 채운다 (T7 판 호환). ctx: 앞뒤 구간 (--context 1 일 때)."""
    out = {"situation": "기타", "stances": [], "episodes": [], "trait_cues": [], "style": "", "schema": SCHEMA}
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
                c = None                                           # 단서 구절이 없는 결과는 지어낸 것으로 보고 버림
            cons = None
            if isinstance(c, dict) and c.get("tag"):
                cph, cok, csrc = ground_ctx(c.get("phrase"), text, ctx)
                cons = {"tag": str(c["tag"]).strip(), "type": c.get("type") if c.get("type") in C_TYPES else None,
                        "phrase": cph, "grounded": cok, "src": csrc,
                        "value": clean_value(c.get("value"), text, ctx)}   # v3: 이 결과가 왜 중요한가 (사슬 C → V)
            ops.append({"tag": str(o["tag"]).strip(), "phrase": ph, "grounded": ok,
                        "sentiment": o.get("sentiment") if o.get("sentiment") in SENT else "중립", "consequence": cons})
        v = s.get("value")
        if isinstance(v, dict) and "evidence" not in v and s.get("evidence_value"):   # v2 형식 (입장 칸에 근거)
            v = {**v, "evidence": s.get("evidence_value")}
        value = clean_value(v, text, ctx)
        ev_p = s.get("evidence_polarity")
        first = ops[0] if ops else None
        out["stances"].append({
            "topic": str(s["topic"]).strip(), "domain": dom, "kind": str(s.get("kind") or s["topic"]).strip(),
            "category": dom if dom in CATEGORIES else "기타",
            "polarity": s.get("polarity") if s.get("polarity") in POLARITY else None,
            "evidence": ev_p if ev_p in EVIDENCE else "추론",
            "trigger": trig, "trigger_grounded": trig_ok, "topic_phrase": trig, "topic_grounded": trig_ok,
            "opinions": ops, "value": value,                         # value: 어느 결과와도 이어지지 않는 이유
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
                if o["consequence"].get("value"):
                    tb.add("V", o["consequence"]["value"]["words"])
        if s.get("value"):
            tb.add("V", s["value"]["words"])


def gold_to_asqp(g):
    """모의 자료의 정답 구조(A 하나) → 원응답 형식. v3: 모의 자료의 가치는 그 결과에서 나온 것이므로 사슬(consequence.value)로 넣는다."""
    out = []
    for s in (g or {}).get("stances") or []:
        a, c, v = s.get("attribute"), s.get("consequence"), s.get("value")
        sent = {"찬성": "긍정", "반대": "부정"}.get(s.get("polarity"), "중립")
        if v:
            v = {**v, "evidence": s.get("evidence_value") or "추론"}
        cons = {**c, "value": v} if c else None
        out.append({**s, "domain": s.get("category"), "trigger": s.get("topic_phrase") or s.get("topic"),
                    "opinions": [{"tag": a["tag"], "phrase": a.get("phrase"), "sentiment": sent, "consequence": cons}] if a else [],
                    "value": None if c else v})
    return {"stances": out}


def _head(u, ctx_on, prev, nxt):
    """[질문] [앞 구간] [답] [뒤 구간] 머리. ctx_on 이 아니면 앞뒤 구간을 넣지 않는다."""
    before = f"[앞 구간 — 맥락으로만 본다]\n{prev or '(없음)'}\n\n" if ctx_on else ""
    after = f"\n[뒤 구간 — 맥락으로만 본다]\n{nxt or '(없음)'}\n" if ctx_on else ""
    h = HEAD.format(question=u.get("question") or NO_QUESTION, before=before, answer=u["text"], after=after)
    return h + ("\n" + CTX_RULE if ctx_on else "\n")


def _usage(metas):
    """호출들의 토큰 사용량 합 (비용 보고용)."""
    return {"calls": len(metas), "tokens_in": sum((m or {}).get("tokens_in") or 0 for m in metas),
            "tokens_out": sum((m or {}).get("tokens_out") or 0 for m in metas),
            "cached": sum(bool((m or {}).get("cached")) for m in metas)}


def extract_one(llm, u, tb, context=0, layers="joint", prev="", nxt=""):
    """발화 하나 → (정리된 추출, meta). context=1 이면 앞뒤 구간을 맥락으로 준다. layers=staged 면 A → C → V 를 따로 묻는다."""
    ctx_on = bool(context)
    ctx = " ".join(x for x in (prev, nxt) if x) if ctx_on else ""
    if llm is None:                                                 # 모의 모드: 모의 자료의 정답 구조를 그대로
        return clean_asqp(gold_to_asqp(u.get("_gold")), u["text"], ctx), {"model": "mock", **_usage([])}
    head = _head(u, ctx_on, prev, nxt)
    lists = LISTS.format(domains=" | ".join(DOMAINS), tags=tb.prompt_block())
    lists_v = LIST_V.format(schwartz="\n".join(f"- {k}: {v}" for k, v in SCHWARTZ19.items()))   # 19칸 (맞는 칸이 없으면 null)
    call = lambda prompt, mt=2000: llm.chat(system=SYSTEM, user=prompt, temperature=0, max_tokens=mt, seed=0, json_mode=True)
    if layers == "joint":                                           # 한 번에 (기본)
        text, meta = call(prompt_joint(head, lists + lists_v))
        return clean_asqp(parse_json(text), u["text"], ctx), {"model": meta.get("model"), **_usage([meta])}
    # 층별: 1) 입장 + A
    text, m1 = call(prompt_a(head, lists))
    raw = parse_json(text) or {}
    sts = [s for s in raw.get("stances") or [] if isinstance(s, dict) and s.get("topic")]
    ops = [(s, o) for s in sts for o in (s.get("opinions") or []) if isinstance(o, dict) and o.get("tag")]
    metas = [m1]
    if ops:                                                         # 2) A 의견마다 C
        lines = "\n".join(f"  {j}. [{s['topic']}] {o['tag']} — 구절: {o.get('phrase') or ''}" for j, (s, o) in enumerate(ops, 1))
        text, m2 = call(prompt_c(head, lines), 1500); metas.append(m2)
        got = {}
        for it in (parse_json(text) or {}).get("items") or []:
            try:
                got[int(it.get("no"))] = it.get("consequence")
            except (TypeError, ValueError):
                continue
        for j, (s, o) in enumerate(ops, 1):
            o["consequence"] = got.get(j) if isinstance(got.get(j), dict) else None
    cs = [(s, o) for s, o in ops if o.get("consequence") and o["consequence"].get("tag")]
    if sts:                                                         # 3) 결과마다 V + 입장마다 (결과와 이어지지 않는) V
        lines = "\n".join(f"  {j}. [{s['topic']} · {o['tag']}] → {o['consequence']['tag']} — 단서: {o['consequence'].get('phrase') or ''}"
                          for j, (s, o) in enumerate(cs, 1))
        lines += ("\n" if lines else "") + "\n".join(f"  S{k}. {s['topic']} ({s.get('polarity')})" for k, s in enumerate(sts, 1))
        text, m3 = call(prompt_v(head, lists_v, lines), 1500); metas.append(m3)
        j3 = parse_json(text) or {}
        for it in j3.get("items") or []:
            try:
                k = int(it.get("no"))
            except (TypeError, ValueError):
                continue
            if 1 <= k <= len(cs):
                cs[k - 1][1]["consequence"]["value"] = it.get("value")
        for it in j3.get("stances") or []:
            k = str(it.get("no") or "").lstrip("Ss")
            if k.isdigit() and 1 <= int(k) <= len(sts):
                sts[int(k) - 1]["value"] = it.get("value")
    return clean_asqp({"stances": sts}, u["text"], ctx), {"model": m1.get("model"), **_usage(metas)}


def neighbors(utts):
    """발화 ID → (앞 구간 글, 뒤 구간 글). 같은 영상 안에서 시간 순서로 (--context 1 용)."""
    by = {}
    for u in utts:
        by.setdefault(u.get("video_id"), []).append(u)
    out = {}
    for vs in by.values():
        vs = sorted(vs, key=lambda u: (u.get("t_start") or 0, u["utt_id"]))
        for i, u in enumerate(vs):
            out[u["utt_id"]] = (vs[i - 1]["text"] if i > 0 else "", vs[i + 1]["text"] if i + 1 < len(vs) else "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="", help="자료 폴더 (없으면 run 안의 모의 자료 → data/influencers)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N발화만 (0=전체)")
    ap.add_argument("--split", default="Train", choices=["Train", "Dev", "Holdout"],
                    help="Train = 관계도용 (기본) / Dev = T6 파라미터 조정용 (extract_dev.jsonl) / Holdout = T6 평가 정답 입장용 (extract_holdout.jsonl)")
    ap.add_argument("--persons", default="", help="이 사람들만 (쉼표, 예: P01,P02). 비우면 전체")
    ap.add_argument("--context", type=int, default=0, choices=[0, 1], help="1 = 앞뒤 구간을 맥락으로 함께 줌 (C·V 단서가 문장을 넘을 때)")
    ap.add_argument("--layers", default="joint", choices=["joint", "staged"], help="joint = A·C·V 한 번에 (기본) / staged = A → C → V 따로 세 번")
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
    nb = neighbors(utts) if a.context else {}                       # 앞뒤 구간은 고른 발화 밖(협찬 등)에서도 가져옴 — 맥락일 뿐
    with open(out_p, "a", encoding="utf-8") as f:
        for i, u in enumerate(keep):
            if u["utt_id"] in done:
                continue
            ext, meta = extract_one(llm, u, tb, a.context, a.layers, *nb.get(u["utt_id"], ("", "")))
            grow_asqp(tb, ext)                                      # 새 꼬리표면 목록에 추가
            rec = {"utt_id": u["utt_id"], "person": u["person"], "video_id": u["video_id"], "date": u["date"],
                   "split": a.split, "question": u.get("question"), "text": u["text"], "ext": ext, "model": meta.get("model"),
                   "setting": {"context": a.context, "layers": a.layers},
                   "usage": {k: meta.get(k) for k in ("calls", "tokens_in", "tokens_out", "cached")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if not is_mock() and (i + 1) % 10 == 0:
                print(f"[{i + 1}/{len(keep)}] {u['utt_id']}")
    if train:                                                       # Dev·Holdout 꼬리표는 Train 목록에 섞지 않음
        write_json(os.path.join(d, "tags.json"), tb.dump())
    n = len(read_jsonl(out_p))
    print(f"추출 완료({a.split}): {n}발화 (제외 — 협찬 {skipped['협찬']}, 구간 밖 {skipped['구간 밖']}) → {out_p}")


if __name__ == "__main__":
    main()
