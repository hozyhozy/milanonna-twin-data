#!/usr/bin/env python3
"""T7 브랜드 지도 + 다층 일치도 (설계 요구 MR6 브랜드 대응, KT3 다층 일치도).

python3 experiments/fittwin/brand_map.py --run mock

1) 브랜드 문구 추출: 인플루언서 발화와 같은 스키마로 — 브랜드가 내세우는 특징(A)과 가치(Schwartz, 지킴/해침), 범주.
2) 특징 → A 클래스 연결: 브랜드 특징 꼬리표를 온톨로지의 A 클래스 중 가장 비슷한 것에 붙인다 (임베딩, 문턱 아래면 미연결).
   브랜드 이름은 이후 단계에 쓰지 않는다 (Layer 2 질의는 특징과 범주만).
3) 다층 일치도 (사람 × 브랜드)
   - 가치 일치: 사람 가치 분포 ↔ 브랜드 가치 벡터 코사인
   - 이유 일치: 브랜드 특징 클래스 중 그 사람이 말해 본 특징의 비중 (꼬리표 겹침)
   - 방향 일치: 겹치는 특징에 대한 그 사람의 본인 점수 β̂ 평균 (+면 좋아하는 특징을 내세운 브랜드)

출력: brand_map.json, congruence.csv
"""
import argparse, os
import numpy as np
from ftcommon import (run_dir, read_json, write_json, write_csv, data_dir, load_corpus, get_llm, parse_json,
                      sim_matrix, load_params, CATEGORIES)
from profiles import by_person, value_profile, cosine, beta_hat, VALUES, EFFECT_SIGN
from common import SCHWARTZ

SYSTEM = "너는 브랜드 소개 문구를 인물 온톨로지와 같은 칸으로 분해하는 코더다. 문구에 없는 것은 채우지 않는다. JSON으로만 답한다."
USER = """[브랜드 문구]
{text}

[A 특징 칸의 뜻] 대상(제품·브랜드)이 어떤 것이라고 내세우나 — 성질이나 규정. 예: "한철이다", "손이 많이 간다", "가격 대비 좋다"
[Schwartz 10칸]
{schwartz}
[범주 목록] {cats}

JSON: {{"category": 범주 하나, "features": [{{"tag": 10자 안팎 꼬리표, "phrase": 문구 속 구절 그대로}}],
        "values": [{{"schwartz": 10칸 중 하나, "effect": "지킴" 또는 "해침", "phrase": 문구 속 구절}}]}}"""


def extract_brand(llm, b):
    """브랜드 하나 → {category, features[{tag, phrase}], values[{schwartz, effect}]}."""
    if llm is None:                                                # 모의 모드: 모의 자료의 정답
        g = b.get("_gold", {})
        return {"category": g.get("category", b.get("category", "기타")),
                "features": [{"tag": t, "phrase": t} for t in g.get("features", [])],
                "values": [{"schwartz": v, "effect": "지킴", "phrase": ""} for v in g.get("values", [])]}
    sch = "\n".join(f"- {k}: {v}" for k, v in SCHWARTZ.items())
    text, _ = llm.chat(system=SYSTEM, user=USER.format(text=b["text"], schwartz=sch, cats=" | ".join(CATEGORIES)),
                       temperature=0, max_tokens=800, seed=0, json_mode=True)
    j = parse_json(text) or {}
    return {"category": j.get("category") if j.get("category") in CATEGORIES else b.get("category", "기타"),
            "features": [f for f in j.get("features") or [] if isinstance(f, dict) and f.get("tag")],
            "values": [v for v in j.get("values") or [] if isinstance(v, dict) and v.get("schwartz") in VALUES]}


def link_features(tags, classes, tau, syn=None):
    """브랜드 특징 꼬리표 → A 클래스 ID (없으면 None). 클래스는 대표 이름과 묶인 꼬리표 모두와 비교."""
    t2c = classes["tag2class"]["A"]
    if syn is not None:                                            # 모의 모드: 정답 묶음으로 바로 연결
        lab2id = {c["label"]: c["id"] for c in classes["A"]}
        return [t2c.get(t) or lab2id.get(syn.get(t)) for t in tags]
    docs, ids = [], []
    for c in classes["A"]:
        for m in [c["label"]] + c["members"]:
            docs.append(m); ids.append(c["id"])                     # 클래스의 모든 표현을 문서로
    S = sim_matrix(tags, docs, "브랜드 특징 연결")
    out = []
    for i, t in enumerate(tags):
        if t in t2c:                                               # 똑같은 꼬리표가 이미 있으면 그대로
            out.append(t2c[t]); continue
        j = int(S[i].argmax()) if S.shape[1] else -1
        out.append(ids[j] if j >= 0 and S[i, j] >= tau else None)   # 문턱 아래면 미연결
    return out


def brand_value_vec(bm):
    v = np.zeros(len(VALUES))
    for x in bm["values"]:
        v[VALUES.index(x["schwartz"])] += EFFECT_SIGN.get(x.get("effect"), 1.0)   # 지키는 가치 +, 해치는 가치 −
    return v


def congruence(bs, bm, kappa, infer_w):
    """한 사람 × 한 브랜드의 세 층 일치도."""
    pv = value_profile(bs, infer_w)
    s_value = cosine(pv, brand_value_vec(bm))                       # 가치 일치
    feats = [f for f in bm["feature_classes"] if f]                 # 연결된 브랜드 특징 클래스
    bh, _ = beta_hat(bs, kappa)
    known = [f for f in feats if f in bh]                           # 그 사람이 말해 본 특징
    s_reason = len(known) / len(feats) if feats else 0.0            # 이유 일치 (겹침 비중)
    s_dir = float(np.mean([bh[f] for f in known])) if known else 0.0   # 방향 일치 (좋아하는 특징이면 +)
    return s_value, s_reason, s_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--tau", type=float, default=0.88, help="특징 → 클래스 연결 문턱 (e5 코사인). TF-IDF면 0.4 정도")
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

    bmap = {}
    for bid, b in brands.items():
        bm = extract_brand(llm, b)
        bm["feature_classes"] = link_features([f["tag"] for f in bm["features"]], classes, a.tau, syn)
        bmap[bid] = bm
    write_json(os.path.join(d, "brand_map.json"), bmap)

    rows = []
    for p, bs in by_person(graph["boxes"]).items():
        for bid, bm in bmap.items():
            sv, sr, sd = congruence(bs, bm, P["kappa"], P["infer_v_weight"])
            rows.append([p, bid, bm["category"], round(sv, 3), round(sr, 3), round(sd, 3)])
    write_csv(os.path.join(d, "congruence.csv"), ["사람", "브랜드", "범주", "가치 일치", "이유 일치", "방향 일치"], rows)
    linked = sum(1 for bm in bmap.values() for f in bm["feature_classes"] if f)
    total = sum(len(bm["feature_classes"]) for bm in bmap.values())
    print(f"브랜드 {len(bmap)} · 특징 {total}개 중 클래스 연결 {linked} · 일치도 {len(rows)}쌍 → congruence.csv")


if __name__ == "__main__":
    main()
