#!/usr/bin/env python3
"""T3 속성 범주 코드북 — 초안 만들기(LLM) → 사람 검토 → v1 고정 (설계 요구 MR3, 덱 11쪽 Ontology Learning).

python3 experiments/fittwin/codebook.py --run mid                      # 초안 + 검토 양식 만들기
python3 experiments/fittwin/codebook.py --run mid --apply 검토.xlsx      # 사람이 고친 양식을 읽어 v1 고정

왜 이렇게 하나
  - 꼬리표(T2)는 작은 표현 차이로도 다른 라벨이 되어, 꼬리표·클래스끼리 겹침을 세면 우연에 가까웠다 (12/02 파일럿).
  - 그래서 계산에는 도메인별로 고정한 '속성 범주'(양극 척도, 반대말은 같은 범주의 −쪽)만 쓰고, 꼬리표는 근거로만 남긴다.
  - 스키마(입장 상자·A·C·V)는 이론에서(top-down), 범주 목록은 데이터에서 LLM이 초안을 내고 사람이 확정한다(bottom-up).

절차
  1) Train 추출(extract.jsonl)의 특징(A) 꼬리표를 도메인별로 모은다.
     서로 다른 꼬리표가 --min-tags 개보다 적은 도메인(과 '기타')은 '소분야'로 모은다 (범주를 만들기에 너무 적음).
     소분야 범주(S-)는 그 작은 도메인들만 쓴다. 패션처럼 큰 도메인은 고를 수 없다.
  2) 도메인(과 소분야)마다 LLM이 꼬리표를 보고 범주 초안을 낸다: 이름 · 정의 · + 쪽 뜻 · − 쪽 뜻 · 예시 꼬리표.
  3) (선택, --common 을 켤 때만) 공통 범주 후보: LLM이 도메인별 초안을 보고 '두 도메인 이상에 되풀이되는 성질'을 0–6개 제안,
     사람이 '유지'라고 적어야 채택. 12/03 결정: 기본은 끔 — 범주는 도메인별(+ 소분야)로만 만든다.
     이유: 설명·검토 부담이 크고, 분야마다 취향이 다른 사람의 근거가 섞이며, 근거가 없는 분야는 Layer 3 HB 가 분야 평균으로 메움.
  4) labeling/1_코드북_검토.xlsx 를 만든다 → 사람이 범주마다 유지/수정/삭제/합치기 를 고르고, 선행연구 대응을 적는다.
  5) --apply 로 검토 양식을 읽어 codebook.json (version v1, reviewed=true) 을 만든다.
     검토 전에는 assign.py 가 초안(codebook_draft.json)을 쓰되 공통 후보는 빼고, 결과에 '검토 전'으로 표시한다.
모의 모드(MOCK_LLM=1)는 모의 자료의 잠재 특징이 모든 도메인에 같이 쓰이므로 내부적으로 공통 묶음 하나로 둔다 (모의 점검용).

v3 (12/04): 결과(C) 코드북 — --slot C
  python3 experiments/fittwin/codebook.py --run mid --slot C                 # 결과 꼬리표로 결과 범주 초안 + 검토 양식
  python3 experiments/fittwin/codebook.py --run mid --slot C --apply 검토.xlsx
  - C 는 분야를 넘어 같은 말이 나오므로("날씬해 보인다": 패션·뷰티) 분야를 나누지 않고 한 묶음('결과', ID C-01…)으로 만든다.
  - 결과 범주도 양극 척도다 (예: 체형 인상 + 날씬해 보인다 / − 뚱뚱해 보인다). 반대말은 같은 범주의 −쪽 (공리 N11).
  - 단계는 'A 바로 위 한 단계의 결과'(기능적 결과)로 맞춘다 — 같은 결과가 단계 차이로 두 범주로 갈라지지 않게
    (Kilwinger & van Dam, 2021: 묶는 수준을 일관되게 정하고 보고).

출력: codebook_draft.json, labeling/1_코드북_검토.xlsx, (--apply 후) codebook.json
      --slot C: codebook_c_draft.json, labeling/1b_결과코드북_검토.xlsx, (--apply 후) codebook_c.json
"""
import argparse, os, random
from collections import defaultdict
from ftcommon import (run_dir, read_jsonl, read_json, write_json, get_llm, parse_json, data_dir, DOMAINS, COMMON, SMALL, C_GROUP)

SYSTEM = ("너는 소비자 연구의 코드북을 만드는 연구자다. 수단–목적 사슬에서 특징(A)은 '대상이 어떤 것이라고 보는가', "
          "즉 대상의 성질이다. 평가어(좋다·별로다·아쉽다), 본인에게 생기는 결과, 가치는 특징이 아니다. JSON으로만 답한다.")
USER = """도메인: {dom}
아래는 여러 사람의 발화에서 뽑은 특징(A) 꼬리표다 (꼬리표 · 사용 횟수 · 사람 수 · 예).
{items}

이 꼬리표들을 묶을 '속성 범주'를 {lo}–{hi}개 만들어라.
규칙
1. 범주 하나는 대상의 성질 하나를 재는 양극 척도다. 반대말은 따로 범주를 만들지 말고 같은 범주의 + 쪽과 − 쪽에 둔다.
   예: 지속성 (+ 오래 간다 / − 한철이다), 자극 (+ 자극이 있다 / − 자극이 없다).
2. 이름은 2–6자의 일반 명사로, 다른 사람·다른 대상에도 쓸 수 있게 짓는다.
3. 범주끼리 겹치지 않게 한다. 평가어·결과·가치는 범주로 만들지 않는다.
4. 꼬리표 대부분이 어느 범주에 들어가게 하되, 억지로 넣지 않는다.
JSON: {{"categories": [{{"name": "이름", "definition": "한 줄 정의", "plus": "+ 쪽 뜻", "minus": "− 쪽 뜻", "examples": ["꼬리표", "..."]}}]}}"""

# (12/07) 축 방식 — 양 끝은 사실, 좋다·싫다는 사람 쪽(감성)에만. induce.py --axis 가 쓴다.
#   왜: 지금 코드북은 대부분 '좋음 ↔ 나쁨' 축이라 방향(dir)과 감성이 93% 같다 → 모든 사람의 취향 β̂ 가 + (axis_diag_t6.md).
AXIS_RULES = (
    "1. 축 하나는 대상의 사실 성질 하나를 재는 양극 척도다. 양 끝(plus · minus)은 관찰할 수 있는 사실로 적고, 좋다·나쁘다를 담지 않는다.\n"
    "   좋은 예: 제형 농도 (plus 꾸덕하다 / minus 묽다), 마무리 (plus 매트하다 / minus 윤기 있다), 품 (plus 넉넉하다 / minus 몸에 붙는다).\n"
    "   나쁜 예: 흡수력 (plus 잘 스며든다 / minus 겉돌고 끈적인다) — 한 끝은 칭찬, 다른 끝은 흠이다.\n"
    "2. 꼬리표에 평가가 섞여 있으면(예: \"기름져서 별로다\") 평가는 버리고 그 밑의 사실(유분이 많다)만 보고 축을 정한다.\n"
    "3. 거의 모든 사람이 같은 끝을 좋아하는 성질(자극, 효과, 번거로움, 가격 부담, 품질 결함 등)은 kind 를 \"품질\"로 둔다. "
    "품질 축만 plus 를 대부분이 좋아하는 끝으로 둔다. 사람마다 좋아하는 끝이 갈릴 수 있는 성질은 kind \"취향\".\n"
    "4. 한 축에 여러 성질을 모으지 않는다 (\"특정 성질이 있다 / 없다\" 꼴 금지). 성분처럼 종류가 많으면 자주 나오는 성질마다 축을 따로 둔다.\n"
    "5. 반대말은 따로 축을 만들지 않고 같은 축의 다른 끝에 둔다. 이름은 2–8자 일반 명사. 축끼리 겹치지 않게. 결과 · 가치는 축으로 만들지 않는다.")
USER_AXIS = """도메인: {dom}
아래는 여러 사람의 발화에서 뽑은 특징(A) 꼬리표다 (꼬리표 · 사용 횟수 · 사람 수 · 예).
{items}

이 꼬리표들을 묶을 '속성 축'을 {lo}–{hi}개 만들어라.
규칙
""" + AXIS_RULES.replace("{", "{{").replace("}", "}}") + """
6. 꼬리표 대부분이 어느 축에 들어가게 하되, 억지로 넣지 않는다.
JSON: {{"categories": [{{"name": "이름", "definition": "한 줄 정의", "plus": "한 끝 (사실)", "minus": "반대 끝 (사실)", "kind": "취향 또는 품질", "examples": ["꼬리표", "..."]}}]}}"""


COMMON_USER = """아래는 도메인별 속성 범주 초안이다 (도메인 · 이름 · 정의).
{cats}

두 도메인 이상에서 되풀이되는 성질(예: 가격, 품질)을 '공통 범주'로 0–6개 제안하라.
규칙
1. 한 도메인에만 있는 성질은 제안하지 않는다. 억지로 채우지 않는다 (없으면 빈 목록).
2. 공통 범주도 양극 척도다 (+ 쪽 / − 쪽). 이름은 2–6자의 일반 명사.
3. examples 에는 이 공통 범주와 겹치는 도메인 범주를 "도메인: 이름" 꼴로 적는다.
JSON: {{"categories": [{{"name": "이름", "definition": "한 줄 정의", "plus": "+ 쪽 뜻", "minus": "− 쪽 뜻", "examples": ["패션: 가격대", "..."]}}]}}"""


SYSTEM_C = ("너는 소비자 연구의 코드북을 만드는 연구자다. 수단–목적 사슬에서 결과(C)는 '그 성질 때문에 쓰는 사람에게 "
            "생기는 일'이다(피부·몸·생활의 변화, 남에게 보이는 모습). 제품의 성질(A), 평가어(좋다·아쉽다), 가치 이름은 "
            "결과가 아니다. JSON으로만 답한다.")
USER_C = """아래는 여러 사람의 발화에서 뽑은 결과(C) 꼬리표다 (꼬리표 · 사용 횟수 · 사람 수 · 예). 분야를 가리지 않고 모았다.
{items}

이 꼬리표들을 묶을 '결과 범주'를 {lo}–{hi}개 만들어라.
규칙
1. 범주 하나는 쓰는 사람에게 생기는 일 하나를 재는 양극 척도다. 반대말은 같은 범주의 + 쪽과 − 쪽에 둔다.
   예: 체형 인상 (+ 날씬해 보인다 / − 뚱뚱해 보인다), 피부 부담 (+ 피부가 편하다 / − 피부가 자극받는다).
2. 이름은 2–6자의 일반 명사로, 여러 분야(뷰티·패션·리빙 …)에 함께 쓸 수 있게 짓는다.
3. 단계를 맞춘다: 성질 바로 위 한 단계의 결과만 범주로 만든다. "자신감이 생긴다"처럼 더 먼 결과나 가치는 만들지 않는다.
4. 범주끼리 겹치지 않게 한다. 제품의 성질·평가어·가치는 범주로 만들지 않는다. 억지로 넣지 않는다.
JSON: {{"categories": [{{"name": "이름", "definition": "한 줄 정의", "plus": "+ 쪽 뜻", "minus": "− 쪽 뜻", "examples": ["꼬리표", "..."]}}]}}"""


def collect_c(recs):
    """결과(C) 꼬리표 → {n 사용 횟수, persons 쓴 사람, ex 예}. 분야를 나누지 않는다 (v3)."""
    out = defaultdict(lambda: {"n": 0, "persons": set(), "ex": []})
    for r in recs:
        for s in r["ext"]["stances"]:
            for o in s.get("opinions") or []:                              # 의견마다 결과는 0–1개
                c = o.get("consequence")
                if not c or not c.get("tag"):
                    continue
                t = out[c["tag"]]
                t["n"] += 1
                t["persons"].add(r["person"])
                if not t["ex"]:                                            # 예 하나만 (프롬프트 길이)
                    t["ex"].append(f"{s['topic']} · {o['tag']}: {(c.get('phrase') or '')[:30]}")
    return out


def parse_cats(text, what):
    """LLM 이 낸 범주 목록을 읽는다. 읽지 못하면 (출력이 길이 제한에서 잘림 등) 빈 초안을 쓰지 않고 멈춘다.
    12/06: 결과 코드북 초안이 3000 토큰에서 잘려 JSON 이 깨졌는데 '범주 0개'로 조용히 저장된 일이 있었음."""
    got = parse_json(text)
    if not isinstance(got, dict) or not isinstance(got.get("categories"), list):
        raise SystemExit(f"{what}: LLM 응답을 읽지 못했습니다 (길이 {len(text)}자, 끝: …{text[-80:]!r}). "
                         f"출력이 잘렸으면 max_tokens 를 늘리거나 범주 상한을 줄이세요. 초안 파일은 쓰지 않았습니다.")
    return [c for c in got["categories"] if isinstance(c, dict) and c.get("name")]


def draft_llm_c(llm, tags):
    """결과 범주 초안 (LLM). 많이 쓴 결과 꼬리표 200개까지만 보여 준다."""
    items = sorted(tags.items(), key=lambda t: (-t[1]["n"], t[0]))[:200]
    lines = "\n".join(f"- {t} · {v['n']}회 · {len(v['persons'])}명 · {v['ex'][0] if v['ex'] else ''}" for t, v in items)
    hi = min(25, max(5, len(tags) // 6))                                   # 결과는 분야 공통이라 상한을 조금 크게
    text, _ = llm.chat(system=SYSTEM_C, user=USER_C.format(items=lines, lo=4, hi=hi),
                       temperature=0, max_tokens=8000, seed=0, json_mode=True)   # 범주 25개 × 예시 → 3000 토큰으로는 잘림
    return parse_cats(text, "결과 범주 초안")


def draft_mock_c(syn_c):
    """모의 모드: 모의 자료의 결과 표현 → 잠재 결과 이름(_mock_c_synonyms.json 의 값)을 결과 범주로."""
    names = sorted({v.lstrip("!") for v in syn_c.values()})
    return [{"name": f, "definition": "(모의)", "plus": f, "minus": f"{f}의 반대",
             "examples": [k for k, v in syn_c.items() if v.lstrip("!") == f][:3]} for f in names]


def collect(recs):
    """도메인 → {A 꼬리표: {n 사용 횟수, persons 쓴 사람, ex 예 구절}}."""
    out = defaultdict(lambda: defaultdict(lambda: {"n": 0, "persons": set(), "ex": []}))
    for r in recs:
        for s in r["ext"]["stances"]:
            ops = s.get("opinions")                                       # 확장 ASQP: 속성 의견 여러 개
            if ops is None:                                               # 예전 스키마: A 하나
                ops = [s["attribute"]] if s.get("attribute") else []
            for a in ops:
                if not a or not a.get("tag"):
                    continue
                t = out[s.get("domain", "기타")][a["tag"]]
                t["n"] += 1
                t["persons"].add(r["person"])
                if len(t["ex"]) < 1:                                       # 예 구절 하나만 (프롬프트 길이)
                    t["ex"].append(f"{s['topic']}: {(a.get('phrase') or '')[:30]}")
    return out


def groups_by_size(tags_by_dom, min_tags):
    """서로 다른 꼬리표가 min_tags 개 이상인 도메인은 따로, 나머지는 '소분야'로 합친다.
    → (묶음 {도메인|소분야: 꼬리표}, 소분야에 들어간 도메인 목록)."""
    groups, pool, small = {}, {}, []
    for dom, tags in tags_by_dom.items():
        if len(tags) >= min_tags and dom != "기타":
            groups[dom] = dict(tags)
        else:
            pool.update(tags)                                              # 작은 도메인·기타 → 소분야
            small.append(dom)
    if pool:
        groups[SMALL] = pool
    return groups, sorted(small)


def dom_code(dom):
    """범주 ID 앞부분: 도메인 목록 순서 D01… / 소분야는 S / 공통은 G."""
    if dom == COMMON:
        return "G"
    if dom == SMALL:
        return "S"
    if dom == C_GROUP:                                                     # v3 결과 코드북
        return "C"
    return f"D{DOMAINS.index(dom) + 1:02d}" if dom in DOMAINS else "D99"


def draft_llm(llm, dom, tags):
    """도메인 하나의 범주 초안 (LLM). 많이 쓴 꼬리표 150개까지만 보여 준다."""
    items = sorted(tags.items(), key=lambda t: (-t[1]["n"], t[0]))[:150]
    lines = "\n".join(f"- {t} · {v['n']}회 · {len(v['persons'])}명 · {v['ex'][0] if v['ex'] else ''}" for t, v in items)
    hi = min(15, max(4, len(tags) // 6))                                   # 꼬리표가 많을수록 범주를 조금 더 (최대 15)
    text, _ = llm.chat(system=SYSTEM, user=USER.format(dom=dom, items=lines, lo=3, hi=hi),
                       temperature=0, max_tokens=6000, seed=0, json_mode=True)
    return parse_cats(text, f"속성 범주 초안 ({dom})")


def draft_common(llm, groups):
    """공통 범주 후보 (LLM). 도메인별 초안을 보고 두 도메인 이상에 되풀이되는 성질만. 사람이 채택해야 들어감."""
    if len(groups) < 2:                                                    # 도메인이 하나뿐이면 공통을 따질 수 없음
        return []
    lines = "\n".join(f"- {dom} · {c['name']} · {c.get('definition', '')}" for dom, cats in groups.items() for c in cats)
    text, _ = llm.chat(system=SYSTEM, user=COMMON_USER.format(cats=lines), temperature=0, max_tokens=3000, seed=0, json_mode=True)
    cats = parse_cats(text, "공통 범주 후보")
    return [{**c, "candidate": True} for c in cats[:6]]                    # candidate: 사람이 '유지'라고 적어야 채택


def draft_mock(syn):
    """모의 모드: 모의 자료의 잠재 특징(_mock_synonyms.json 의 값)을 공통 범주로."""
    feats = sorted({v.lstrip("!") for v in syn.values()})
    return [{"name": f, "definition": "(모의)", "plus": f"{f}이 있다", "minus": f"{f}의 반대",
             "examples": [k for k, v in syn.items() if v.lstrip("!") == f][:3]} for f in feats]


def write_review_form(path, draft):
    """사람 검토용 엑셀: 읽는 법 / 범주 검토 / 범주 추가 / 목록."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    F, B = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    HEAD, FILL = PatternFill("solid", fgColor="D9D9D9"), PatternFill("solid", fgColor="FFF2CC")   # 머리 / 사람이 채울 칸
    wb = Workbook()
    ws = wb.active
    ws.title = "읽는 법"
    is_c = draft.get("slot") == "C"                                         # v3 결과(C) 코드북은 안내문이 다름
    guide_c = [
        "결과 범주 코드북 검토 양식입니다 (T3-C). LLM이 Train 결과(C) 꼬리표를 보고 만든 초안을 사람이 확정합니다.",
        "결과 범주 = 제품을 써서 쓰는 사람에게 생기는 일 하나를 재는 양극 척도. 반대말은 같은 범주의 + 쪽 / − 쪽입니다",
        "  (예: 체형 인상 + 날씬해 보인다 / − 뚱뚱해 보인다, 피부 부담 + 피부가 편하다 / − 피부가 자극받는다).",
        "결과 범주는 분야를 나누지 않습니다. 뷰티·패션·리빙 … 모든 분야가 같은 목록을 씁니다 (도메인 칸은 '" + C_GROUP + "').",
        "'범주 검토' 시트의 연노랑 칸만 채웁니다.",
        "  판단: 유지 / 수정 / 삭제 / 합치기 중 하나 (비우면 유지).",
        "  수정이면 '수정 이름'·'수정 정의'·'수정 + 쪽'·'수정 − 쪽' 중 바꿀 것만 적습니다.",
        "  합치기면 '합칠 범주 ID'에 남길 범주의 ID를 적습니다 (이 범주의 꼬리표가 그쪽으로 갑니다).",
        "  선행연구 대응: 같은 결과가 선행연구(수단–목적 사슬 연구 등)에 있으면 문헌·결과 이름을 적고, 없으면 '데이터만'이라고 적습니다.",
        "빠진 범주가 있으면 '범주 추가' 시트에 적습니다. 도메인 칸은 비워도 됩니다 (결과 범주로 들어갑니다).",
        "점검 기준",
        "  ① 제품의 성질(A)이 범주가 되지 않았나. 제품을 보거나 성분·스펙만으로 알 수 있으면 A입니다 (예: '지속력이 좋다'는 A, '수정 화장을 덜 한다'는 C).",
        "  ② 평가어(좋다·편하다·만족스럽다)나 가치(자신감·안전·체면)가 범주가 되지 않았나.",
        "  ③ 단계가 맞나. 성질 바로 위 한 단계의 결과여야 합니다 ('자신감이 생긴다'는 너무 멉니다).",
        "  ④ 반대말이 다른 범주로 갈라지지 않았나.  ⑤ 두 범주가 같은 뜻이 아닌가.  ⑥ 여러 분야에 함께 쓸 수 있는 이름인가.",
        "  ⑦ 이론 비교: '결과 유형' 칸에 기능적 결과(몸·생활에 직접 생기는 일: 피부가 편하다, 수정 화장을 덜 한다) 또는",
        "     심리사회적 결과(남의 눈·기분·관계: 날씬해 보인다, 세련돼 보인다) 중 하나를 고릅니다 (Olson & Reynolds, 1983).",
        "     둘 다 아니면 비우고 메모에 이유를 적습니다. 기능적 결과가 하나도 없거나 한쪽에 몰리면 목록을 다시 봅니다.",
        "  ⑧ 배정을 한 번 돌린 뒤 codebook_c_check.md 를 봅니다: 포괄률(배정된 결과 비율)이 낮으면 빠진 범주를 '범주 추가'에,",
        "     결과의 1% 미만인 범주는 삭제·합치기 후보로 봅니다 (Boughanmi et al., 2025: 포괄률 약 76%, 1% 미만 항목은 뺌).",
        "다 채우면: python3 experiments/fittwin/codebook.py --run <run> --slot C --apply 이 파일 → codebook_c.json",
        "  그다음: assign.py --slot C (결과 꼬리표 배정) → forms.py (3b_결과범주_배정_확인.xlsx 로 배정을 사람이 확인)",
    ]
    for i, t in enumerate(guide_c if is_c else [
        "속성 범주 코드북 검토 양식입니다 (T3). LLM이 Train 꼬리표를 보고 만든 초안을 사람이 확정합니다.",
        "범주 = 대상의 성질 하나를 재는 양극 척도. 반대말은 같은 범주의 + 쪽 / − 쪽입니다 (예: 지속성 + 오래 간다 / − 한철이다).",
        "'범주 검토' 시트의 연노랑 칸만 채웁니다.",
        "  판단: 유지 / 수정 / 삭제 / 합치기 중 하나 (비우면 유지).",
        "  수정이면 '수정 이름'·'수정 정의'·'수정 + 쪽'·'수정 − 쪽' 중 바꿀 것만 적습니다.",
        "  합치기면 '합칠 범주 ID'에 남길 범주의 ID를 적습니다 (이 범주의 꼬리표가 그쪽으로 갑니다).",
        "  선행연구 대응: 같은 속성이 선행연구에 있으면 문헌·속성 이름을 적고, 없으면 '데이터만'이라고 적습니다.",
        "도메인 칸이 '소분야'인 범주(S-)는 꼬리표가 적은 도메인들을 모아 만든 것입니다. 그 도메인들만 씁니다 (아래 줄에 목록).",
    ] + ([
        "도메인 칸이 '공통'인 범주(G-)는 LLM이 제안한 후보입니다 (--common). 모든 도메인이 쓰게 되므로, 채택하려면 판단에 '유지'(또는 '수정')를 적습니다. 비우면 버립니다.",
        "  공통 범주를 채택했다면, 같은 뜻의 도메인 범주(예: 패션 '가격대')는 판단 '합치기' + 합칠 범주 ID에 G- ID를 적어 하나로 모읍니다.",
    ] if any(c.get("candidate") for cats in draft["domains"].values() for c in cats) else []) + [
        "빠진 범주가 있으면 '범주 추가' 시트에 적습니다.",
        "점검 기준: ① 평가어(좋다·아쉽다)·결과·가치가 범주가 되지 않았나 ② 반대말이 다른 범주로 갈라지지 않았나 ③ 두 범주가 같은 뜻이 아닌가",
        "  ④ 배정을 한 번 돌린 뒤 codebook_check.md 를 봅니다: 포괄률(배정된 의견 비율)이 낮으면 빠진 범주를 '범주 추가'에,",
        "     의견의 1% 미만인 범주는 삭제·합치기 후보로 봅니다 (Boughanmi et al., 2025: 포괄률 약 76%, 1% 미만 항목은 뺌).",
        "  ⑤ 이론 비교: '선행연구 대응'에 같은 속성이 있는 문헌을 적습니다 (예: 의류 속성 Abraham-Murali & Littrell, 1995).",
        "다 채우면: python3 experiments/fittwin/codebook.py --run <run> --apply 이 파일",
        "소분야에 들어간 도메인: " + (", ".join(draft.get("small_domains") or []) or "없음"),
    ], 1):
        ws.cell(i, 1, t).font = F
    ws.column_dimensions["A"].width = 120

    ws = wb.create_sheet("범주 검토")
    cols = ["도메인", "범주 ID", "이름(초안)", "정의(초안)", "+ 쪽", "− 쪽", "예시 꼬리표", "꼬리표 수(초안 예시)",
            "판단", "수정 이름", "수정 정의", "수정 + 쪽", "수정 − 쪽", "합칠 범주 ID", "선행연구 대응"] \
        + (["결과 유형"] if is_c else []) + ["메모"]                       # v3: 결과는 이론 유형(기능적/심리사회적)도 적음
    for j, c in enumerate(cols, 1):
        x = ws.cell(1, j, c); x.font = B; x.fill = HEAD
    row = 2
    for dom, cats in draft["domains"].items():
        for c in cats:
            vals = [dom, c["id"], c["name"], c.get("definition", ""), c.get("plus", ""), c.get("minus", ""),
                    " | ".join(c.get("examples", [])), len(c.get("examples", []))]
            for j, v in enumerate(vals, 1):
                ws.cell(row, j, v).font = F
            if c.get("candidate"):
                ws.cell(row, cols.index("메모") + 1, "공통 후보: 채택하려면 판단에 '유지'").font = F
            for j in range(9, len(cols) + 1):
                ws.cell(row, j).fill = FILL                                # 사람이 채울 칸
            row += 1
    dv = DataValidation(type="list", formula1='"유지,수정,삭제,합치기"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{max(row, 3)}")
    if is_c:
        dv2 = DataValidation(type="list", formula1='"기능적,심리사회적"', allow_blank=True)
        ws.add_data_validation(dv2)
        dv2.add(f"P2:P{max(row, 3)}")
    for j, w in enumerate([10, 9, 12, 30, 16, 16, 40, 8, 9, 12, 24, 14, 14, 10, 24] + ([12] if is_c else []) + [20], 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    for r in ws.iter_rows(min_row=2):
        for x in r:
            x.alignment = Alignment(wrap_text=True, vertical="top")

    ws = wb.create_sheet("범주 추가")
    add_cols = ["도메인", "이름", "정의", "+ 쪽", "− 쪽", "선행연구 대응"] + (["결과 유형"] if is_c else []) + ["메모"]
    for j, c in enumerate(add_cols, 1):
        x = ws.cell(1, j, c); x.font = B; x.fill = HEAD
    ex = ([C_GROUP, "(예시 — 지우고 쓰세요) 피부 부담", "제품을 쓴 뒤 피부가 받는 부담", "피부가 편하다", "피부가 자극받는다", "데이터만", "기능적", ""]
          if is_c else
          ["패션", "(예시 — 지우고 쓰세요) 관리 편의", "세탁·보관이 쉬운 정도", "관리가 쉽다", "관리가 까다롭다", "Abraham-Murali & Littrell (1995)", ""])
    for j, v in enumerate(ex, 1):
        ws.cell(2, j, v).font = Font(name="Arial", size=10, italic=True, color="808080")
    for r in range(3, 30):
        for j in range(1, len(add_cols) + 1):
            ws.cell(r, j).fill = FILL
    wb.save(path)


def apply_review(path, draft):
    """채운 검토 양식 → 확정 코드북 사전."""
    import pandas as pd
    s = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()   # NaN → ""
    df = pd.read_excel(path, sheet_name="범주 검토", dtype=str)
    old = {c["id"]: (dom, c) for dom, cats in draft["domains"].items() for c in cats}
    book, alias = defaultdict(list), {}
    for _, r in df.iterrows():
        cid = s(r.get("범주 ID"))
        if cid not in old:
            continue
        dom, c = old[cid]
        act = s(r.get("판단")) or ("삭제" if c.get("candidate") else "유지")    # 공통 후보는 비우면 버림
        if act == "삭제":
            alias[cid] = None                                              # 이 범주로 배정된 꼬리표는 '없음'
            continue
        if act == "합치기" and s(r.get("합칠 범주 ID")) in old:
            alias[cid] = s(r.get("합칠 범주 ID"))
            continue
        book[dom].append({"id": cid,
                          "name": s(r.get("수정 이름")) or c["name"], "definition": s(r.get("수정 정의")) or c.get("definition", ""),
                          "plus": s(r.get("수정 + 쪽")) or c.get("plus", ""), "minus": s(r.get("수정 − 쪽")) or c.get("minus", ""),
                          "examples": c.get("examples", []), "literature": s(r.get("선행연구 대응")),
                          **({"c_type": s(r.get("결과 유형"))} if draft.get("slot") == "C" else {})})
    add = pd.read_excel(path, sheet_name="범주 추가", dtype=str)
    for i, r in add.iterrows():
        name = s(r.get("이름"))
        if not name or name.startswith("(예시"):
            continue
        dom = C_GROUP if draft.get("slot") == "C" else s(r.get("도메인"))   # 결과 코드북은 분야 공통 한 묶음
        if not dom:                                                        # 도메인 없는 추가 범주는 어디에 둘지 모름
            print(f"[건너뜀] 범주 추가 '{name}': 도메인 칸이 비어 있음 (패션·뷰티… 또는 '소분야')")
            continue
        cid = f"{dom_code(dom)}-N{i + 1:02d}"                              # 사람이 추가한 범주
        book[dom].append({"id": cid, "name": name, "definition": s(r.get("정의")), "plus": s(r.get("+ 쪽")),
                          "minus": s(r.get("− 쪽")), "examples": [], "literature": s(r.get("선행연구 대응")),
                          **({"c_type": s(r.get("결과 유형"))} if draft.get("slot") == "C" else {})})
    out = {"version": "v1", "reviewed": True, "domains": dict(book), "alias": alias,
           "small_domains": draft.get("small_domains", [])}
    if draft.get("slot"):
        out["slot"] = draft["slot"]                                        # 결과 코드북 표시 유지
    return out


def sample_recs(recs, n, seed=0):
    """초안용 표본: n발화만 무작위 (재현 가능). n=0 이거나 자료가 적으면 전체."""
    if not n or len(recs) <= n:
        return recs
    print(f"초안 표본: Train 추출 {len(recs)}발화 중 {n}발화 (seed {seed})")
    return random.Random(seed).sample(sorted(recs, key=lambda r: r["utt_id"]), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--data", default="")
    ap.add_argument("--min-tags", type=int, default=12, help="이보다 꼬리표가 적은 도메인은 '소분야'로 모음")
    ap.add_argument("--apply", default="", help="사람이 채운 1_코드북_검토.xlsx → codebook.json (v1 고정)")
    ap.add_argument("--common", action="store_true",
                    help="(선택) 여러 도메인에 되풀이되는 공통 범주 후보(G-)를 LLM이 제안. 기본은 끔 (12/03: 도메인별로만)")
    ap.add_argument("--slot", default="A", choices=["A", "C"], help="A = 속성 범주 (분야별, 기본) / C = 결과 범주 (분야 공통, v3)")
    ap.add_argument("--sample", type=int, default=0,
                    help="(전체 자료용) Train 추출 중 N발화만 무작위로 골라 초안을 만든다 (0=전체). Boughanmi et al. (2025)은 표본 리뷰로 목록을 만듦")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = run_dir(a.run)
    if a.slot == "C":                                                      # v3: 결과 코드북은 따로
        return main_c(a, d)
    draft_p = os.path.join(d, "codebook_draft.json")
    if a.apply:                                                            # 4) 검토 반영
        book = apply_review(a.apply, read_json(draft_p))
        write_json(os.path.join(d, "codebook.json"), book)
        n = sum(len(v) for v in book["domains"].values())
        print(f"코드북 v1 고정: 범주 {n}개 (도메인 {len(book['domains'])}) → codebook.json. assign.py 를 다시 실행하세요.")
        return
    recs = sample_recs(read_jsonl(os.path.join(d, "extract.jsonl")), a.sample, a.seed)
    if not recs:
        raise SystemExit("extract.jsonl 이 없습니다. extract_stances.py 를 먼저 실행하세요.")
    llm = get_llm("tagger")
    draft = {"version": "draft", "reviewed": False, "domains": {}, "small_domains": []}
    if llm is None:                                                        # 모의 모드
        syn = read_json(os.path.join(data_dir(a.run, a.data), "_mock_synonyms.json"))
        groups = {COMMON: draft_mock(syn)}
    else:
        by_size, draft["small_domains"] = groups_by_size(collect(recs), a.min_tags)
        groups = {dom: draft_llm(llm, dom, tags) for dom, tags in by_size.items()}
        if a.common:                                                       # 선택: 공통 후보 (사람이 채택). 기본은 끔
            common = draft_common(llm, groups)
            if common:
                groups[COMMON] = common
    for dom, cats in groups.items():
        draft["domains"][dom] = [{"id": f"{dom_code(dom)}-{i + 1:02d}", **c} for i, c in enumerate(cats)]
    write_json(draft_p, draft)
    os.makedirs(os.path.join(d, "labeling"), exist_ok=True)
    form = os.path.join(d, "labeling", "1_코드북_검토.xlsx")
    write_review_form(form, draft)
    for dom, cats in draft["domains"].items():
        print(f"{dom}{' (후보)' if dom == COMMON and any(c.get('candidate') for c in cats) else ''}: 범주 초안 {len(cats)}개 — "
              + ", ".join(c["name"] for c in cats))
    if draft["small_domains"]:
        print("소분야로 모은 도메인: " + ", ".join(draft["small_domains"]))
    print(f"→ {draft_p}\n사람 검토 양식: {form}")


def main_c(a, d):
    """결과(C) 코드북: 초안(LLM) → 사람 검토 양식 → --apply 로 codebook_c.json (v1 고정)."""
    draft_p = os.path.join(d, "codebook_c_draft.json")
    if a.apply:                                                            # 검토 반영
        book = apply_review(a.apply, read_json(draft_p))
        write_json(os.path.join(d, "codebook_c.json"), book)
        n = sum(len(v) for v in book["domains"].values())
        print(f"결과 코드북 v1 고정: 범주 {n}개 → codebook_c.json. assign.py --slot C 를 다시 실행하세요.")
        return
    recs = sample_recs(read_jsonl(os.path.join(d, "extract.jsonl")), a.sample, a.seed)   # Train 추출만 (MR7)
    if not recs:
        raise SystemExit("extract.jsonl 이 없습니다. extract_stances.py 를 먼저 실행하세요.")
    tags = collect_c(recs)
    if not tags:
        raise SystemExit("결과(C) 꼬리표가 없습니다. 추출 지시문 v2(C 추론)로 다시 추출했는지 확인하세요.")
    llm = get_llm("tagger")
    if llm is None:                                                        # 모의 모드
        syn_c = read_json(os.path.join(data_dir(a.run, a.data), "_mock_c_synonyms.json"))
        cats = draft_mock_c(syn_c)
    else:
        cats = draft_llm_c(llm, tags)
    draft = {"version": "draft", "reviewed": False, "slot": "C",
             "domains": {C_GROUP: [{"id": f"C-{i + 1:02d}", **c} for i, c in enumerate(cats)]}, "small_domains": []}
    write_json(draft_p, draft)
    os.makedirs(os.path.join(d, "labeling"), exist_ok=True)
    form = os.path.join(d, "labeling", "1b_결과코드북_검토.xlsx")
    write_review_form(form, draft)
    print(f"결과 범주 초안 {len(cats)}개 (결과 꼬리표 {len(tags)}개에서) — " + ", ".join(c["name"] for c in cats))
    print(f"→ {draft_p}\n사람 검토 양식: {form}")


if __name__ == "__main__":
    main()
