#!/usr/bin/env python3
"""⑥ 새 질문에 쓰기 — 판단 규칙은 본인 상자에서, 대상 인식만 비슷한 사람에게서 빌린다.

예시 페이지 "꼬리표에서 관계도까지" 6단계(2026-11-25 개정)를 코드로 옮긴 것입니다.
answer.py 가 이 모듈을 불러 O2(대상 인식 빌림)·O3(찬반 통째 빌림, 대조군) 프롬프트를 만듭니다.

흐름 (페이지 6단계의 번호와 같음)
  ② 후보 상자 모으기   : 질문과 모든 사람의 입장 상자를 임베딩으로 비교 → 가까운 상자 (후보일 뿐)
  ③ 아는 것/모르는 것  : 본인 상자 중 질문과 아주 가까운 것이 있으면 '이미 아는 대상' → 빌리지 않음
  ④ 비슷한 사람 찾기   : 찬반 일치(1차) · 이유 A·C 겹침(2차) · 가치 V 겹침(3차)
  ⑤ 대상 인식 모으기   : 다른 사람의 후보 상자에서 '특징 A'만 모아 유사도로 무게 → 찬반은 모으지 않음
  ⑥ 판단 규칙 적용     : 우세한 특징에 본인 규칙(A → C → 찬반)이 있나 → 답한다 / 단서를 달아 답한다 / 보류
  ⑦ LLM에 주는 것      : [본인 판단 규칙] [대상 인식 · 빌림] [확신] [지시] 블록

중요한 한계 (2026-11-25 기준)
  - 지금 데이터(data/anon)에는 P01 한 사람뿐이라 실제 데이터로는 빌릴 사람이 없습니다.
    다른 사람의 graph.json 을 --others 로 넣어야 O2·O3가 의미가 있습니다. 다른 사람이 없으면 O2는 O1과 같은 근거로 돌아갑니다.
  - 아래 CFG 의 숫자(문턱값, 무게, ½ 규칙)는 제가 정한 출발값이며 근거 있는 값이 아닙니다(추론).
    파일럿 데이터로 정해야 합니다.

자체 점검(모델·API 없이): python3 experiments/ontology/borrow.py --selftest
  → 페이지의 P01~P04 예시를 그대로 넣어, 6단계와 같은 결과(일시성 vs 희소성, '단서를 달아 답한다')가 나오는지 봅니다.
"""
import math                                   # 코사인 계산에 쓰는 제곱근
from collections import Counter, defaultdict  # Counter: 개수 세기, defaultdict: 기본값 있는 사전

# ---------------------------------------------------------------------------
# 설정값 — 모두 출발값(추론). 근거가 생기면 바꿀 것.
# ---------------------------------------------------------------------------
CFG = {
    # 임베딩(e5)과 TF-IDF는 유사도 숫자의 크기가 달라서 문턱값을 따로 둔다.
    "emb":   {"known": 0.90, "topic_match": 0.88},   # e5: 0.9 이상이면 거의 같은 말
    "tfidf": {"known": 0.60, "topic_match": 0.45},   # 문자 n-gram: 값이 전반적으로 낮음
    "cand_k": 12,            # ② 후보로 모을 다른 사람 상자 수
    "own_k": 8,              # 본인 규칙 후보로 볼 본인 상자 수(질문과 가까운 순)
    "w": {"agree": 0.4, "reason": 0.3, "value": 0.3},   # ④ 세 신호의 무게 (판단 + 가치 모드)
    "low_cap": 0.30,         # ④ 판단이 겹친 짝이 없을 때(V·이유 분포만 있을 때) 유사도 상한 = '낮음'
    "ev_weight": {"직접 진술": 1.0, "관찰": 0.75, "추론": 0.5},   # 근거 등급별 무게 (추론 = ½)
    "dominant": 0.60,        # ⑥ 한 특징의 무게 비율이 이 이상이면 '인식이 한쪽으로 모임'
    "rule_agree": 0.75,      # ⑥ 같은 특징의 본인 규칙 중 다수 찬반의 비율이 이 미만이면 '본인 규칙이 갈림'
    "show_perc": 4,          # ⑦ LLM에 보여 줄 대상 인식 수
    "show_rule": 2,          # ⑦ 특징마다 보여 줄 본인 상자 수 (질문과 가까운 순). 나머지는 찬반 개수로만
}


def level(s):
    """유사도 숫자를 페이지의 말로 바꾼다 (높음 / 중간 / 낮음)."""
    return "높음" if s >= 0.66 else "중간" if s >= 0.33 else "낮음"


def cosine(a, b):
    """두 개수 사전(Counter)의 코사인 유사도. 겹치는 게 없거나 한쪽이 비면 0."""
    keys = set(a) | set(b)                                   # 두 사전에 나온 모든 키
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)      # 같은 키끼리 곱해서 더함
    na = math.sqrt(sum(v * v for v in a.values()))           # a의 길이
    nb = math.sqrt(sum(v * v for v in b.values()))           # b의 길이
    return dot / (na * nb) if na and nb else 0.0


def ev_w(grade):
    """근거 등급 글자 → 무게. '추론(…)'처럼 뒤에 설명이 붙어도 앞 글자로 판단."""
    g = (grade or "").strip()
    for k, v in CFG["ev_weight"].items():
        if g.startswith(k):
            return v
    return CFG["ev_weight"]["추론"]          # 모르면 가장 보수적으로(추론 취급)


def reasons(b):
    """상자의 이유 꼬리표 집합 = 특징 A + 결과 C (없는 칸은 빼고)."""
    out = set()
    if b["hasAttribute"]:
        out.add(("A", b["hasAttribute"]))       # ("A", "일시성") 처럼 칸 이름을 붙여 A와 C가 섞이지 않게
    if b["hasConsequence"]:
        out.add(("C", b["hasConsequence"]))
    return out


# ---------------------------------------------------------------------------
# ④ 비슷한 사람 찾기
# ---------------------------------------------------------------------------
def value_profile(boxes):
    """한 사람의 가치 분포와 그 근거 등급.
    돌려주는 것: (칸별 개수, 근거 무게 평균)
      예) 안전(추론) 1개 → ({'안전': 1}, 0.5) / 안전(직접 진술) 2개 → ({'안전': 2}, 1.0)
    개수는 '무엇을 중요하게 여기나'(방향), 근거 무게는 '그걸 얼마나 믿을 수 있나'(신뢰)로 따로 쓴다.
    (코사인은 크기를 무시하므로, 근거 무게를 개수에 곱하면 ½이 사라진다 — 그래서 분리)"""
    prof, ws = Counter(), []
    for b in boxes:
        cells = [c for c in (b.get("schwartz") or []) if c and c != "해당 없음"]
        for cell in cells:
            prof[cell] += 1
        if cells:
            ws.append(ev_w(b.get("valueEvidence")))
    return prof, (sum(ws) / len(ws) if ws else 0.0)


def reason_profile(boxes):
    """한 사람의 이유 분포: A·C 꼬리표가 몇 번 나왔나. 함께 말한 대상이 없을 때 대신 쓴다."""
    prof = Counter()
    for b in boxes:
        for r in reasons(b):
            prof[r] += 1
    return prof


def person_similarity(me_boxes, other_boxes, topic_sim, mode="judg_val", how="emb"):
    """본인과 다른 한 사람의 유사도.

    me_boxes, other_boxes : 두 사람의 입장 상자 목록
    topic_sim(a_list, b_list) : 대상 글자 목록 두 개를 받아 유사도 행렬을 돌려주는 함수 (임베딩 또는 TF-IDF)
    mode : 'judg'(판단 겹침만) | 'judg_val'(판단 + 가치, 기본) | 'val'(가치만) — 페이지 ⑩의 비교 조건
    돌려주는 것: {'sim': 0~1, 'level': 말, 'agree', 'reason', 'value', 'n_pairs'} — 나중에 기록으로 남김
    """
    th = CFG[how]["topic_match"]
    # 짝 = (본인 상자, 그 사람 상자). 두 가지 길로 짝을 짓는다 (페이지 ④ "함께 말한(또는 가까운) 대상" + 3단계 "사슬로 모으기")
    #   (가) 대상이 같거나 가까움 : 대상 글자 유사도 ≥ topic_match
    #   (나) 대상은 달라도 이유가 겹침 : A·C 꼬리표가 하나라도 같음 (예: 유행하는 옷 ↔ 세일 충동구매, 둘 다 일시성 → 쓸모가 끝남)
    # 본인 상자마다 점수(대상 유사도 + 이유 자카드)가 가장 높은 짝 하나만 쓴다.
    pairs = []
    if me_boxes and other_boxes:
        M = topic_sim([b["hasTopic"] for b in me_boxes], [b["hasTopic"] for b in other_boxes])
        for i, a in enumerate(me_boxes):
            best, best_score = None, 0.0
            for j, b in enumerate(other_boxes):
                ra, rb = reasons(a), reasons(b)
                jac = len(ra & rb) / len(ra | rb) if (ra | rb) else 0.0
                near = M[i][j] >= th
                if not near and jac == 0:                    # 대상도 멀고 이유도 안 겹치면 짝이 아님
                    continue
                score = float(M[i][j]) + jac
                if score > best_score:
                    best, best_score = b, score
            if best is not None:
                pairs.append((a, best))

    # 1차: 찬반 일치 — 같으면 1, 한쪽이 '조건부'면 0.5, 반대면 0
    def agree1(a, b):
        if a["hasPolarity"] == b["hasPolarity"]:
            return 1.0
        return 0.5 if "조건부" in (a["hasPolarity"], b["hasPolarity"]) else 0.0
    agree = sum(agree1(a, b) for a, b in pairs) / len(pairs) if pairs else None

    # 2차: 이유 겹침 — 짝마다 A·C 꼬리표 집합의 자카드(겹친 수 / 합친 수). 짝이 없으면 전체 분포의 코사인으로 대신
    if pairs:
        js = []
        for a, b in pairs:
            ra, rb = reasons(a), reasons(b)
            if ra or rb:
                js.append(len(ra & rb) / len(ra | rb))
        reason = sum(js) / len(js) if js else 0.0
    else:
        reason = cosine(reason_profile(me_boxes), reason_profile(other_boxes))

    # 3차: 가치 겹침 = (Schwartz 분포 코사인) × (두 사람 중 낮은 쪽의 근거 무게)
    #   → 둘 다 직접 진술이면 그대로, 한쪽이라도 추론이면 ½ (페이지 ④ 무게 규칙)
    (vp_me, ev_me), (vp_o, ev_o) = value_profile(me_boxes), value_profile(other_boxes)
    value = cosine(vp_me, vp_o) * min(ev_me, ev_o)

    w = CFG["w"]
    if mode == "val":                                        # ③ 가치만 (비교용) — 상한 없이 그대로
        sim = value
    elif mode == "judg":                                     # ① 판단 겹침만 (비교용)
        sim = (w["agree"] * agree + w["reason"] * reason) / (w["agree"] + w["reason"]) if pairs else min(reason, CFG["low_cap"])
    else:                                                    # ② 판단 + 가치 (이 설계의 기본)
        if pairs:
            sim = w["agree"] * agree + w["reason"] * reason + w["value"] * value
        else:
            # 함께 말한 대상이 없으면 판단 정보가 없다 → 이유 분포·가치만으로 재되 '낮음'을 넘지 않게
            # (페이지 규칙: V만 겹치면 유사도는 낮음까지 — 같은 가치에서 다른 입장이 나올 수 있으므로)
            sim = min((reason + value) / 2, CFG["low_cap"])
    return {"sim": round(sim, 3), "level": level(sim), "agree": agree, "reason": round(reason, 3),
            "value": round(value, 3), "n_pairs": len(pairs)}


# ---------------------------------------------------------------------------
# ②~⑥ 한 질문에 대해
# ---------------------------------------------------------------------------
def own_rules(own_boxes):
    """본인 판단 규칙 사전: 특징 A 꼬리표 → [그 특징이 나온 본인 상자들].
    찬반 근거가 '추론'인 상자는 규칙으로 쓰지 않는다(본인이 찬반을 말하지 않았으므로)."""
    rules = defaultdict(list)
    for b in own_boxes:
        if b["hasAttribute"] and not (b.get("evidence") or "").startswith("추론"):
            rules[b["hasAttribute"]].append(b)
    return rules


def decide(question_i, qsim_own, qsim_other, own_boxes, other_boxes, psim, how="emb"):
    """한 질문에 대해 ②~⑥을 하고, 무엇을 LLM에 줄지 정한다.

    question_i : 질문 번호 (유사도 행렬의 행)
    qsim_own   : 질문 × 본인 상자 유사도 행렬
    qsim_other : 질문 × 다른 사람 상자 유사도 행렬 (다른 사람이 없으면 None)
    psim       : {사람 ID: person_similarity 결과}
    돌려주는 것(trace): 이 질문에서 무엇을 보고 어떻게 정했는지 — borrow_trace.jsonl 에 그대로 남겨 나중에 확인
    """
    i = question_i
    t = {"mode": None, "perceptions": [], "rules": [], "decision": None, "used": []}   # used: 무게가 붙은 다른 사람 상자 ID

    # ③ 이미 아는 대상인가: 본인 상자 중 질문과 아주 가까운 것이 있으면 빌리지 않는다
    if len(own_boxes) and qsim_own[i].max() >= CFG[how]["known"]:
        t["mode"] = "known"
        t["decision"] = "본인만 (이미 아는 대상)"
        return t
    if qsim_other is None or not len(other_boxes):
        t["mode"] = "no_others"
        t["decision"] = "본인만 (빌릴 사람 없음)"
        return t

    # ② 후보: 다른 사람 상자 중 질문과 가까운 cand_k개 (특징 A가 있는 것만 — 빌리는 게 특징이므로)
    order = qsim_other[i].argsort()[::-1]
    cands = [j for j in order if other_boxes[j]["hasAttribute"]][:CFG["cand_k"]]

    # ⑤ 대상 인식 모으기: 특징마다 (질문 가까움 × 사람 유사도) 를 더한다. 찬반은 모으지 않는다.
    weight, who = Counter(), defaultdict(set)
    for j in cands:
        b = other_boxes[j]
        p = psim.get(b["hasHolder"], {"sim": 0.0})
        wgt = max(float(qsim_other[i][j]), 0.0) * p["sim"]
        if wgt <= 0:
            continue
        weight[b["hasAttribute"]] += wgt
        who[b["hasAttribute"]].add(b["hasHolder"])
        t["used"].append(b["id"])
    total = sum(weight.values())
    if total <= 0:
        t["mode"] = "no_perception"
        t["decision"] = "본인만 (모을 대상 인식 없음)"
        return t
    for tag, w in weight.most_common():
        t["perceptions"].append({"attribute": tag, "share": round(w / total, 3),
                                 "people": [{"id": h, "level": psim[h]["level"]} for h in sorted(who[tag])]})

    # ⑥ 본인 판단 규칙 적용 — 질문과 가까운 본인 상자만이 아니라 본인 전체 상자에서 특징이 같은 규칙을 찾는다
    rules = own_rules(own_boxes)
    pos = {b["id"]: k for k, b in enumerate(own_boxes)}            # 본인 상자 → 유사도 행렬의 열 번호
    for p in t["perceptions"][:CFG["show_perc"]]:
        for b in rules.get(p["attribute"], []):
            t["rules"].append({"attribute": p["attribute"], "box": b["id"], "consequence": b["hasConsequence"],
                               "polarity": b["hasPolarity"], "phrase": b["phrases"].get("attribute") or b["phrases"].get("topic"),
                               "evidence": b.get("evidence"), "qsim": round(float(qsim_own[i][pos[b["id"]]]), 3)})
    top = t["perceptions"][0]
    top_rules = [r for r in t["rules"] if r["attribute"] == top["attribute"]]
    pol_count = Counter(r["polarity"] for r in top_rules)          # 우세한 특징에 대한 본인 찬반 개수
    t["top_rule_polarity"] = dict(pol_count)
    if not top_rules:
        t["decision"] = "보류한다"                # 우세한 인식에 대한 본인 규칙이 없음
    elif pol_count.most_common(1)[0][1] / len(top_rules) < CFG["rule_agree"]:
        t["decision"] = "단서를 달아 답한다"       # 같은 특징에 대한 본인 규칙이 찬성·반대로 갈림
    elif top["share"] >= CFG["dominant"]:
        t["decision"] = "답한다"                   # 인식이 한쪽으로 모이고 그 특징에 본인 규칙이 있음
    else:
        t["decision"] = "단서를 달아 답한다"       # 인식이 갈림
    t["mode"] = "borrow"
    return t


# ---------------------------------------------------------------------------
# ⑦ LLM에 주는 블록
# ---------------------------------------------------------------------------
INSTRUCT = {
    "답한다": "찬반과 이유는 [본인 판단 규칙]에서만 가져오세요. 다른 사람의 찬반·가치·일화는 쓰지 마세요.",
    "단서를 달아 답한다": "찬반과 이유는 [본인 판단 규칙]에서만 가져오세요. 대상을 어떻게 보느냐가 사람마다 갈리므로, "
                       "단정하지 말고 '이런 거라면' 같은 조건을 다세요. 다른 사람의 찬반·가치·일화는 쓰지 마세요.",
    "보류한다": "이 대상의 주된 특징에 대해 본인이 판단한 기록이 없습니다. 찬반을 단정하지 말고, "
              "무엇을 보고 정할지 조건을 말하거나 되물으세요. 다른 사람의 찬반·가치·일화는 쓰지 마세요.",
}


def rules_block(t, person_name):
    """[본인 판단 규칙] 블록. 빌려 온 특징 중 본인 기록에 규칙이 있는 것만 적는다. O2·O3가 함께 쓴다."""
    if not t["rules"]:
        return ""
    out = [f"[본인 판단 규칙 · {person_name}의 기록]"]
    by_attr = defaultdict(list)                                    # 특징별로 묶기
    for r in t["rules"]:
        by_attr[r["attribute"]].append(r)
    for attr, rs in by_attr.items():
        cnt = Counter(r["polarity"] for r in rs)
        out.append(f"- {attr}: 본인 기록 {len(rs)}개 (" + " · ".join(f"{k} {v}" for k, v in cnt.most_common()) + ")")
        for r in sorted(rs, key=lambda r: -r["qsim"])[:CFG["show_rule"]]:   # 질문과 가까운 본인 상자만 예로
            out.append(f"    {attr} → {r['consequence'] or '-'} → {r['polarity']} "
                       f"({r['box']}, 근거 {r['evidence']}): \"{(r['phrase'] or '')[:60]}\"")
    return "\n".join(out)


def borrow_block(t, person_name):
    """O2: trace(t)를 LLM에 줄 글로 바꾼다. 빌린 것과 본인 것을 꼬리표로 나눠 적는다."""
    out = [rules_block(t, person_name)] if t["rules"] else []
    out.append("[대상 인식 · 다른 사람 · 빌림] 이 질문의 대상을 다른 사람들은 이런 특징으로 봤습니다 (찬반은 빌리지 않음):")
    for p in t["perceptions"][:CFG["show_perc"]]:
        ppl = ", ".join(f"{x['id']} 유사도 {x['level']}" for x in p["people"])
        mine = "본인 규칙 있음" if any(r["attribute"] == p["attribute"] for r in t["rules"]) else "본인 규칙 없음"
        out.append(f"- {p['attribute']} {round(p['share'] * 100)}% ({ppl}) · {mine}")
    out.append(f"[확신] {t['decision']}")
    out.append(f"[지시] {INSTRUCT[t['decision']]}")
    return "\n".join(out)


def whole_block(t, other_by_id, psim, box_line, person_name, top=8):
    """O3 대조군: O2와 같은 후보 상자를 찬반·이유·가치째 그대로 준다.
    O2와 O3는 '무엇을 빌리나'만 다르다 — O2는 특징 A만, O3는 상자 통째로."""
    out = [rules_block(t, person_name)] if t["rules"] else []
    out.append("[비슷한 사람들의 입장 — 참고 (다른 사람의 기록, 통째로)]")
    for bid in t["used"][:top]:
        b = other_by_id[bid]
        out.append(f"{b['hasHolder']}(유사도 {psim[b['hasHolder']]['level']}) " + box_line(b))
    out.append("[지시] 본인 기록을 먼저 따르고, 다른 사람의 입장은 참고만 하세요.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 자체 점검: 페이지 6단계 예시 (발화와 인물은 설명용으로 지어낸 것)
# ---------------------------------------------------------------------------
def _box(id_, who, topic, pol, a, c, cells, vev, ev="직접 진술", phrase=""):
    """점검용 상자 하나 (build.py 가 만드는 상자와 같은 칸 이름)."""
    return {"id": id_, "type": "Stance", "hasHolder": who, "hasTopic": topic, "hasPolarity": pol,
            "hasAttribute": a, "hasConsequence": c, "schwartz": cells, "valueEvidence": vev, "evidence": ev,
            "hasValue": None, "valueEffect": None, "phrases": {"topic": phrase, "attribute": phrase}}


def selftest():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from retrieve import embed_tfidf                     # 모델 없이 도는 문자 n-gram 유사도

    boxes = [
        _box("ST-0001", "P01", "유행하는 옷", "반대", "일시성", "쓸모가 끝남", ["안전"], "추론", phrase="한철 지나면 못 입거든요"),
        _box("ST-0002", "P01", "요즘 옷차림", "반대", "획일성", None, [], None),
        _box("ST-0003", "P02", "세일 충동구매", "반대", "일시성", "쓸모가 끝남", ["안전"], "직접 진술"),
        _box("ST-0021", "P02", "한정판 운동화", "반대", "일시성", None, [], None, phrase="유행 지나면 그냥 신발"),
        _box("ST-0004", "P03", "남들 다 하는 것", "반대", "획일성", "내가 드러나지 않음", ["자기주도"], "직접 진술"),
        _box("ST-0034", "P03", "한정판 운동화", "찬성", "희소성", None, [], None, phrase="구하기 어려워서 오래 간직"),
        _box("ST-0047", "P04", "한정판 시계", "찬성", "희소성", None, ["안전"], "직접 진술", phrase="갈수록 귀해져요"),
    ]
    me = [b for b in boxes if b["hasHolder"] == "P01"]
    others = [b for b in boxes if b["hasHolder"] != "P01"]
    text = lambda b: f"{b['hasTopic']} {b['phrases']['topic']}"
    q = ["한정판 운동화 어때요?"]
    for mode in ["judg", "judg_val", "val"]:
        psim = {h: person_similarity(me, [b for b in others if b["hasHolder"] == h], embed_tfidf, mode, "tfidf")
                for h in sorted({b["hasHolder"] for b in others})}
        t = decide(0, embed_tfidf(q, [text(b) for b in me]), embed_tfidf(q, [text(b) for b in others]),
                   me, others, psim, "tfidf")
        print(f"\n===== 사람 찾기 기준: {mode} =====")
        for h, p in psim.items():
            print(f"  {h}: 유사도 {p['sim']} ({p['level']}) · 찬반 일치 {p['agree']} · 이유 {p['reason']} · 가치 {p['value']} · 짝 {p['n_pairs']}")
        print(borrow_block(t, "P01"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
