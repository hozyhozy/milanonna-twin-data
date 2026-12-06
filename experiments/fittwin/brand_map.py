#!/usr/bin/env python3
"""T7 브랜드 지도 + 다층 일치도 (설계 요구 MR6 브랜드 대응, KT3 다층 일치도).

python3 experiments/fittwin/brand_map.py --run mock

1) 브랜드 문구 추출: 인플루언서 발화와 같은 A·C·V 스키마로, 질문만 브랜드 입장으로 바꿈
   A 특징  이 제품이 어떤 것이라고 '내세우나'
   C 결과  쓰면 고객에게 무엇이 생긴다고 '약속하나'
   V 가치  어떤 가치를 지킨다고 '말하나' (Schwartz 칸 + 지킴/해침)
   브랜드가 직접 쓴 글(제품 상세·브랜드 소개)만 넣는다. 인플루언서의 말·리뷰는 넣지 않는다 (정답 누출).
2) 클래스 연결 (A → A 클래스, C → C 클래스): 임베딩으로 후보 클래스 몇 개를 찾고,
   LLM이 "같은 뜻 / 반대 뜻 / 관계없음"을 판정한다.
     같은 뜻   → 그 클래스, 부호 +1
     반대 뜻   → 그 클래스, 부호 −1  (예: "유행을 타지 않는다" ↔ 일시성 클래스)
     관계없음  → 미연결
   임베딩만 쓰면 "유행을 탄다"와 "유행을 타지 않는다"가 매우 비슷하게 나와 반대 뜻이 같은 클래스에 붙는다.
   그러면 일시성을 싫어하는 사람이 '유행 안 타는 코트'도 싫어한다고 예측돼 정반대가 된다 — 그래서 판정을 둔다.
   브랜드 이름은 이 단계 이후로 쓰지 않는다 (Layer 2 질의는 특징과 범주만).
3) 다층 일치도 (사람 × 브랜드)
   - 가치 일치     사람 가치 분포 ↔ 브랜드 가치 벡터 코사인
   - 이유 일치(A)  브랜드 특징 클래스 중 그 사람이 말해 본 특징의 비중
   - 이유 일치(C)  브랜드가 약속한 결과 클래스 중 그 사람이 말해 본 결과의 비중
   - 방향 일치     겹치는 특징에 대한 본인 점수 β̂ × 부호의 평균 (+면 좋아하는 쪽을 내세운 브랜드)

출력: brand_map.json, brand_links.csv (연결 판정 검토용), congruence.csv
"""
import argparse, os
import numpy as np
from ftcommon import (run_dir, read_json, write_json, write_csv, data_dir, load_corpus, get_llm, parse_json,
                      sim_matrix, load_params, CATEGORIES)
from profiles import by_person, value_profile, cosine, beta_hat, VALUES, EFFECT_SIGN
from ftcommon import value_axes                                    # v3: 가치 이름(19칸 또는 예전 10칸) → 19칸
from common import SCHWARTZ

SYSTEM = "너는 브랜드 소개 문구를 인물 온톨로지와 같은 칸으로 분해하는 코더다. 문구에 없는 것은 채우지 않는다. JSON으로만 답한다."
USER = """[브랜드 문구 — 브랜드가 직접 쓴 글]
{text}

칸의 뜻 (수단-목적 사슬: 제품 → A → C → V)
- A 특징: 이 제품이 어떤 것이라고 내세우나 — 제품의 성질. 예: "한철이다", "손이 많이 간다", "가격 대비 좋다", "유행을 타지 않는다"
    부정 표현은 부정 그대로 쓴다 ("유행을 타지 않는다"를 "유행"으로 줄이지 않는다).
- C 결과: 쓰면 고객에게 무엇이 생긴다고 약속하나. 예: "오래 입는다", "피부가 덜 상한다"
    C에 Schwartz 가치의 이름이나 뜻("안전해진다")을 그대로 쓰지 않는다. 그런 말은 values에 넣는다.
- V 가치: 어떤 가치를 지킨다고 말하나 — Schwartz 칸 하나와 효과(지킴/해침). 문구에 근거가 없으면 넣지 않는다.

[Schwartz 10칸]
{schwartz}
[범주 목록] {cats}

모든 phrase는 문구에 실제로 있는 문자열을 그대로 복사한다. 꼬리표는 10자 안팎.
JSON: {{"category": 범주 하나,
        "features": [{{"tag": 꼬리표, "phrase": 구절}}],
        "consequences": [{{"tag": 꼬리표, "phrase": 구절}}],
        "values": [{{"schwartz": 10칸 중 하나, "effect": "지킴" 또는 "해침", "phrase": 구절}}]}}"""

LINK_SYSTEM = "너는 꼬리표가 기존 개념 클래스와 같은 뜻인지, 반대 뜻인지, 관계없는지 판정한다. 반대말을 같은 뜻으로 보지 않는다. JSON으로만 답한다."
LINK_USER = """칸: {slot}
브랜드 꼬리표: "{tag}"   (원문 구절: "{phrase}")

후보 클래스 (ID · 대표 이름 · 묶인 표현 예):
{cands}

이 꼬리표와 가장 맞는 클래스 하나를 고르고 관계를 판정하라.
- "같음": 같은 성질을 말함 (예: "금방 질린다" ↔ 일시성)
- "반대": 그 성질의 반대를 말함 (예: "유행을 타지 않는다" ↔ 일시성, "로고가 없다" ↔ 과시성)
- "무관": 어느 후보와도 같거나 반대가 아님 → class는 null
JSON: {{"class": "클래스 ID 또는 null", "relation": "같음|반대|무관", "reason": "한 문장"}}"""


def extract_brand(llm, b):
    """브랜드 하나 → {category, features[{tag, phrase}], consequences[{tag, phrase}], values[{schwartz, effect}]}."""
    if llm is None:                                                # 모의 모드: 모의 자료의 정답
        g = b.get("_gold", {})
        return {"category": g.get("category", b.get("category", "기타")),
                "features": [{"tag": t, "phrase": t} for t in g.get("features", [])],
                "consequences": [{"tag": t, "phrase": t} for t in g.get("consequences", [])],
                "values": [{"schwartz": v, "effect": "지킴", "phrase": ""} for v in g.get("values", [])]}
    sch = "\n".join(f"- {k}: {v}" for k, v in SCHWARTZ.items())
    text, _ = llm.chat(system=SYSTEM, user=USER.format(text=b["text"], schwartz=sch, cats=" | ".join(CATEGORIES)),
                       temperature=0, max_tokens=900, seed=0, json_mode=True)   # 온도 0: 같은 문구면 같은 추출
    j = parse_json(text) or {}

    def tags(key):                                                 # 꼬리표가 있는 항목만, 구절이 원문에 있는지 표시
        return [{"tag": str(x["tag"]).strip(), "phrase": x.get("phrase") or "",
                 "grounded": bool(x.get("phrase")) and x["phrase"] in b["text"]}
                for x in j.get(key) or [] if isinstance(x, dict) and x.get("tag")]
    return {"category": j.get("category") if j.get("category") in CATEGORIES else b.get("category", "기타"),
            "features": tags("features"), "consequences": tags("consequences"),
            "values": [v for v in j.get("values") or [] if isinstance(v, dict) and value_axes(v.get("schwartz") or "")]}


def candidates_for(tags, classes_slot, top):
    """꼬리표마다 임베딩이 가장 가까운 클래스 top개 (클래스의 대표 이름과 묶인 표현 모두와 비교해 최댓값)."""
    docs, ids = [], []
    for c in classes_slot:
        for m in [c["label"]] + c["members"]:
            docs.append(m); ids.append(c["id"])                     # 클래스의 모든 표현을 문서로
    S = sim_matrix(tags, docs, "브랜드 꼬리표 → 클래스 후보")
    out = []
    for i in range(len(tags)):
        best = {}
        for j, cid in enumerate(ids):
            best[cid] = max(best.get(cid, -1.0), float(S[i, j]))   # 클래스별 최고 유사도
        out.append(sorted(best, key=lambda c: -best[c])[:top])
    return out


def link(slot, items, classes, llm, syn, top):
    """브랜드 꼬리표들 → [(클래스 ID 또는 None, 부호 +1/−1, 관계, 이유)]."""
    cls = classes[slot]
    t2c = classes["tag2class"][slot]
    by_id = {c["id"]: c for c in cls}
    if not items:
        return []
    if llm is None:                                                # 모의 모드: 정답 묶음 ('!'로 시작하면 반대 뜻)
        lab2id = {c["label"]: c["id"] for c in cls}
        out = []
        for it in items:
            t = it["tag"]
            if t in t2c:
                out.append((t2c[t], 1, "같음", "(모의) 같은 꼬리표"))
                continue
            s = (syn or {}).get(t, "")
            neg = s.startswith("!")
            cid = lab2id.get(s.lstrip("!"))
            out.append((cid, -1 if neg else 1, ("반대" if neg else "같음") if cid else "무관", "(모의)"))
        return out
    cands = candidates_for([it["tag"] for it in items], cls, top) if cls else [[] for _ in items]
    out = []
    for it, cs in zip(items, cands):
        if not cs:
            out.append((None, 1, "무관", "후보 클래스 없음")); continue
        block = "\n".join(f"- {c} · {by_id[c]['label']} · {', '.join(by_id[c]['members'][:4])}" for c in cs)
        text, _ = llm.chat(system=LINK_SYSTEM, user=LINK_USER.format(slot={"A": "특징 A", "C": "결과 C"}[slot],
                           tag=it["tag"], phrase=it.get("phrase", ""), cands=block),
                           temperature=0, max_tokens=200, seed=0, json_mode=True)
        j = parse_json(text) or {}
        rel, cid = j.get("relation"), j.get("class")
        if rel not in ("같음", "반대") or cid not in by_id:           # 무관이거나 후보 밖 ID면 미연결
            out.append((None, 1, "무관", j.get("reason", ""))); continue
        out.append((cid, -1 if rel == "반대" else 1, rel, j.get("reason", "")))
    return out


def brand_value_vec(bm):
    v = np.zeros(len(VALUES))
    for x in bm["values"]:
        for name19, share in value_axes(x["schwartz"]):          # 예전 10칸 이름이면 하위 가치에 나눠 담음
            v[VALUES.index(name19)] += share * EFFECT_SIGN.get(x.get("effect"), 1.0)   # 지키는 가치 +, 해치는 가치 −
    return v


def feature_signs(bm):
    """{A 클래스: 부호} — 브랜드가 그 성질을 내세우면 +1, 그 반대를 내세우면 −1."""
    return {c: s for c, s in zip(bm["feature_classes"], bm.get("feature_signs", [1] * len(bm["feature_classes"]))) if c}


def congruence(bs, bm, kappa, infer_w):
    """한 사람 × 한 브랜드의 일치도: (가치, 이유 A, 이유 C, 방향)."""
    pv = value_profile(bs, infer_w)
    s_value = cosine(pv, brand_value_vec(bm))                       # 가치 일치
    sg = feature_signs(bm)
    bh, _ = beta_hat(bs, kappa)
    known = [f for f in sg if f in bh]                              # 그 사람이 말해 본 특징
    s_reason_a = len(known) / len(sg) if sg else 0.0                # 이유 일치(A): 겹침 비중
    mine_c = {b["C"] for b in bs if b.get("C")}                     # 그 사람이 말해 본 결과 클래스
    bc = [c for c in bm.get("consequence_classes", []) if c]
    s_reason_c = len([c for c in bc if c in mine_c]) / len(bc) if bc else 0.0   # 이유 일치(C)
    s_dir = float(np.mean([sg[f] * bh[f] for f in known])) if known else 0.0   # 방향: 반대 뜻이면 부호를 뒤집음
    return s_value, s_reason_a, s_reason_c, s_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--top", type=int, default=5, help="LLM 판정에 넘길 후보 클래스 수 (임베딩 상위)")
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = data_dir(a.run, a.data)
    _, _, brands, _ = load_corpus(ddir)
    classes = read_json(os.path.join(d, "classes.json"))
    graph = read_json(os.path.join(d, "graph.json"))
    P = load_params(a.run)
    llm = get_llm("tagger")
    syn_p = os.path.join(ddir, "_mock_synonyms.json")
    syn = read_json(syn_p) if (llm is None and os.path.exists(syn_p)) else None

    bmap, link_rows = {}, []
    for bid, b in brands.items():
        bm = extract_brand(llm, b)
        la = link("A", bm["features"], classes, llm, syn, a.top)   # 특징 → A 클래스 (+ 부호)
        lc = link("C", bm["consequences"], classes, llm, syn, a.top)   # 결과 → C 클래스 (+ 부호)
        bm["feature_classes"] = [x[0] for x in la]
        bm["feature_signs"] = [x[1] for x in la]
        bm["consequence_classes"] = [x[0] for x in lc]
        bm["consequence_signs"] = [x[1] for x in lc]
        bmap[bid] = bm
        for slot, items, ls in (("A", bm["features"], la), ("C", bm["consequences"], lc)):
            for it, (cid, sgn, rel, why) in zip(items, ls):
                link_rows.append([bid, slot, it["tag"], it.get("phrase", ""), cid, rel, why])
    write_json(os.path.join(d, "brand_map.json"), bmap)
    write_csv(os.path.join(d, "brand_links.csv"), ["브랜드", "칸", "브랜드 꼬리표", "원문 구절", "클래스", "관계", "판정 이유"], link_rows)

    rows = []
    for p, bs in by_person(graph["boxes"]).items():
        for bid, bm in bmap.items():
            sv, sra, src, sd = congruence(bs, bm, P["kappa"], P["infer_v_weight"])
            rows.append([p, bid, bm["category"], round(sv, 3), round(sra, 3), round(src, 3), round(sd, 3)])
    write_csv(os.path.join(d, "congruence.csv"), ["사람", "브랜드", "범주", "가치 일치", "이유 일치(A)", "이유 일치(C)", "방향 일치"], rows)
    rel_count = {r: sum(1 for x in link_rows if x[5] == r) for r in ("같음", "반대", "무관")}
    print(f"브랜드 {len(bmap)} · 꼬리표 연결 — 같음 {rel_count['같음']}, 반대 {rel_count['반대']}, 무관 {rel_count['무관']} "
          f"(brand_links.csv) · 일치도 {len(rows)}쌍 → congruence.csv")


if __name__ == "__main__":
    main()
