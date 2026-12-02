#!/usr/bin/env python3
"""T6 처음 보는 브랜드 추론 — Layer 1–3 (설계 요구 MR5, 덱 Figure 5).

python3 experiments/fittwin/infer.py --run mock                 # Dev·Holdout 언급 전체에 O1과 제거 조건 예측
python3 experiments/fittwin/infer.py --run mock --conds O1      # O1만

Layer 1 사람 유사도
  Sim(P,Q) = max(λ, w_AC·S_AC + w_V·S_V)
  (2026-12-02: 찬반 일치 S_pol 제거 — Layer 2가 빌리는 것은 찬반이 아니라 '어떤 특징의 물건인가'라는 인식이므로,
   유사도도 '같은 것을 같은 이유·가치로 보는가'만 잰다. 찬반 성향은 S_V에 이미 일부 반영되고, 범주 평균이라 거칠었음)
  S_AC  공유(2명 이상) A·C 클래스 집합의 자카드
  S_V   Schwartz 가치 분포 코사인 (추론된 가치 0.5배, 음수는 0)
Layer 2 특징 인식 투표
  질의 = 브랜드 지도(T7)의 특징 꼬리표 + 제품 범주 (브랜드 이름은 쓰지 않음)
  질의와 가까운 상위 k개 상자의 '특징(A) 클래스'만 기록 — 찬반은 기록하지 않음 (다른 사람의 찬반을 빌리지 않음)
  표 무게 w_k = 관련성(질의↔상자) × Sim(P, 상자 주인) → 특징 분포 π(a)
Layer 3 본인 판단
  β̂(P,a) 본인 상자의 찬반으로 추정, 상자가 적으면 본인 평균 쪽으로 당김 (κ)
  U = Σ π(a)·s(a)·β̂(P,a) (본인 점수가 있는 특징만), 덮는 비중 c = 본인 점수가 있는 특징의 π 합
  s(a) 브랜드 지도가 그 특징의 '반대'를 내세운다고 판정한 클래스면 −1, 아니면 +1
       (예: "유행을 타지 않는다" → 일시성 클래스, s = −1 → 일시성을 싫어하는 사람에게는 + 쪽)
  입장: U ≥ θ 지지 / U ≤ −θ 거절 / 그 사이 조건부      확신: c ≥ c_hi 답 / c < c_lo 보류 / 그 사이 단서

제거 조건 (평가 2)
  O1-list      사슬 연결 제거 — 특징과 찬반의 연결을 끊음 (언급한 특징이면 모두 본인 평균 점수)
  O1-noborrow  인식 투표 제거 — 투표 없이 브랜드 특징을 균등하게 π로 씀
  O1-Vonly     가치만 — U = 본인 가치 분포 ↔ 브랜드 가치 코사인, c = 브랜드 가치 중 본인이 말해 본 가치의 비중
  O1-pol       찬반까지 빌림 (대조군) — 같은 투표 상자의 '찬반'을 표 무게로 평균해 U로 씀 (다른 사람의 찬반을 그대로 가져옴)
               설계 주장 "인식만 빌리고 찬반은 본인 것"을 시험하려는 비교 조건. O1 > O1-pol 이어야 설계가 맞음

출력: predictions_O1.jsonl 등 (조건마다 한 파일), sim_persons.csv
"""
import argparse, os
from collections import defaultdict
import numpy as np
from ftcommon import (run_dir, read_json, write_jsonl, write_csv, data_dir, load_corpus, load_params, split_of,
                      sim_matrix)
from profiles import by_person, value_profile, cosine, feature_set, beta_hat
from brand_map import brand_value_vec, feature_signs

CONDS = ["O1", "O1-list", "O1-noborrow", "O1-Vonly", "O1-pol"]


def box_text(b):
    """상자를 질의와 비교할 글: 범주 + 대상 + 특징 꼬리표 (찬반은 넣지 않음)."""
    return " ".join(x for x in [b["category"], b["topic"], b["A_tag"]] if x)


def query_text(bm):
    """브랜드 지도 → 질의 글: 범주 + 특징 꼬리표들 (브랜드 이름 없음)."""
    return " ".join([bm["category"]] + [f["tag"] for f in bm["features"]])


class Twin:
    """온톨로지(상자들)와 파라미터를 들고 사람 × 브랜드 입장을 계산한다."""

    def __init__(self, graph, classes, params):
        self.P = params
        self.boxes = [b for b in graph["boxes"] if b["A"] and b["score"] is not None]   # 투표에 쓸 상자 (특징이 있는 것)
        self.bp = by_person(graph["boxes"])                                              # 사람 → 모든 상자
        shared = {c["id"] for k in ("A", "C") for c in classes[k] if c["status"] == "클래스"}   # 2명 이상 공유 클래스
        self.vp = {p: value_profile(bs, params["infer_v_weight"]) for p, bs in self.bp.items()}
        self.fs = {p: feature_set(bs, shared) for p, bs in self.bp.items()}
        self.persons = sorted(self.bp)
        self._sim = {}                                                                   # Sim(P,Q) 캐시
        self._bh = {}                                                                    # (사람, link) → β̂ 캐시
        self.btext = [box_text(b) for b in self.boxes]

    # ----- Layer 1 -----
    def parts(self, p, q):
        """(S_AC, S_V)."""
        u = self.fs[p] | self.fs[q]
        s_ac = len(self.fs[p] & self.fs[q]) / len(u) if u else 0.0                     # 자카드
        s_v = max(0.0, cosine(self.vp[p], self.vp[q]))                                 # 음수 코사인은 0
        return s_ac, s_v

    def sim(self, p, q):
        if p == q:
            return 1.0                                                                  # 본인 상자는 무게 1
        key = (p, q) if p < q else (q, p)
        if key not in self._sim:
            w_ac, w_v = self.P["w"]                                                     # 두 가중치 (합 1)
            s_ac, s_v = self.parts(p, q)
            s = w_ac * s_ac + w_v * s_v
            self._sim[key] = max(self.P["lam"], s)                                      # 하한 λ
        return self._sim[key]

    # ----- Layer 2 -----
    def vote_list(self, p, rel, k):
        """상위 k개 투표 상자의 자세한 목록 [(상자, 관련성, 사람 유사도, 표 무게)] — 빌림 추적(report.py)에도 씀."""
        top = np.argsort(-rel)[:k]                                                      # 질의와 가까운 상위 k개
        out = []
        for j in top:
            b = self.boxes[j]
            r, sm = max(0.0, float(rel[j])), self.sim(p, b["holder"])
            out.append((b, r, sm, r * sm))                                              # 표 무게 = 관련성 × 사람 유사도
        return out

    def votes(self, p, rel, k):
        """관련성 벡터(상자마다) → 특징 분포 π(a). 상위 k개 상자의 A 클래스만 기록."""
        acc = defaultdict(float)
        for b, _, _, w in self.vote_list(p, rel, k):
            acc[b["A"]] += w                                                            # 특징만 기록 (찬반은 안 봄)
        tot = sum(acc.values())
        return {a: v / tot for a, v in acc.items()} if tot > 0 else {}

    def bh(self, p, link=True):
        key = (p, link)
        if key not in self._bh:
            self._bh[key] = beta_hat(self.bp.get(p, []), self.P["kappa"], link)[0]
        return self._bh[key]

    # ----- Layer 3 -----
    def decide(self, U, c):
        th = self.P["theta"]
        stance = "지지" if U >= th else "거절" if U <= -th else "조건부"
        conf = "답" if c >= self.P["c_hi"] else "보류" if c < self.P["c_lo"] else "단서"
        return stance, conf

    def predict(self, p, bm, rel, cond="O1"):
        """사람 p × 브랜드 지도 bm (rel = 질의↔상자 관련성) → 예측 한 건."""
        if cond == "O1-Vonly":                                                          # 가치만
            bv = brand_value_vec(bm)
            U = cosine(self.vp.get(p, np.zeros_like(bv)), bv)
            said = [i for i, x in enumerate(bv) if x != 0]
            c = float(np.mean([self.vp[p][i] != 0 for i in said])) if said and p in self.vp else 0.0
            s, conf = self.decide(U, c)
            return {"pred": s, "confidence": conf, "U": round(U, 4), "c": round(c, 4), "pi": {}, "evidence": []}
        if cond == "O1-pol":                                                            # 대조군: 투표 상자의 찬반을 그대로 평균
            vl = [(b, w) for b, _, _, w in self.vote_list(p, rel, self.P["k"]) if w > 0]
            tot = sum(w for _, w in vl)
            U = sum(w * b["score"] for b, w in vl) / tot if tot > 0 else 0.0           # 남의 찬반까지 빌림
            s, conf = self.decide(U, 1.0 if tot > 0 else 0.0)
            return {"pred": s, "confidence": conf, "U": round(U, 4), "c": 1.0 if tot > 0 else 0.0, "pi": {},
                    "evidence": [b["id"] for b, _ in vl[:3]]}
        if cond == "O1-noborrow":                                                       # 투표 없이 브랜드 특징 균등
            feats = [f for f in bm["feature_classes"] if f]
            pi = {f: 1 / len(feats) for f in feats} if feats else {}
        else:
            pi = self.votes(p, rel, self.P["k"])
        bh = self.bh(p, link=(cond != "O1-list"))
        sg = feature_signs(bm)                                                          # 브랜드가 반대를 내세운 클래스는 −1
        cov = [a for a in pi if a in bh]                                                # 본인 점수가 있는 특징
        U = sum(pi[a] * sg.get(a, 1) * bh[a] for a in cov)                              # U = Σ π(a)·s(a)·β̂(P,a)
        c = sum(pi[a] for a in cov)                                                     # 덮는 비중
        s, conf = self.decide(U, c)
        own = [b for b in self.bp.get(p, []) if b["A"] in cov]                          # 근거: 해당 특징의 본인 상자
        own.sort(key=lambda b: -pi[b["A"]])
        return {"pred": s, "confidence": conf, "U": round(U, 4), "c": round(c, 4),
                "pi": {a: round(v, 3) for a, v in sorted(pi.items(), key=lambda t: -t[1])[:5]},
                "evidence": [b["id"] for b in own[:3]]}


def relevance(twin, bmaps):
    """브랜드 지도 목록 × 상자 관련성 행렬 (한 번에 계산)."""
    return sim_matrix([query_text(bm) for bm in bmaps], twin.btext, "Layer 2 질의–상자 관련성")


def predict_mentions(twin, mentions, bmap, conds, rel_by_brand):
    out = {c: [] for c in conds}
    for m in mentions:
        bm = bmap[m["brand_id"]]
        for c in conds:
            r = twin.predict(m["person"], bm, rel_by_brand[m["brand_id"]], c)
            out[c].append({"cond": c, "mention_id": m["mention_id"], "person": m["person"], "brand_id": m["brand_id"],
                           "split": split_of(m["date"]), **r})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--conds", default=",".join(CONDS))
    a = ap.parse_args()
    d = run_dir(a.run)
    _, _, _, mentions = load_corpus(data_dir(a.run, a.data))
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    bmap = read_json(os.path.join(d, "brand_map.json"))
    P = load_params(a.run)
    twin = Twin(graph, classes, P)
    ids = list(bmap)
    R = relevance(twin, [bmap[i] for i in ids])
    rel = {bid: R[i] for i, bid in enumerate(ids)}
    mentions = [m for m in mentions if m["person"] in twin.bp and not m.get("sponsored")]   # 트윈이 있는 사람, 비협찬만
    preds = predict_mentions(twin, mentions, bmap, a.conds.split(","), rel)
    for c, rows in preds.items():
        write_jsonl(os.path.join(d, f"predictions_{c}.jsonl"), rows)
    write_csv(os.path.join(d, "sim_persons.csv"), ["P", "Q", "S_AC", "S_V", "Sim"],
              [[p, q, *[round(x, 3) for x in twin.parts(p, q)], round(twin.sim(p, q), 3)]
               for i, p in enumerate(twin.persons) for q in twin.persons[i + 1:]])
    print(f"예측: 언급 {len(mentions)}건 × 조건 {len(preds)} → predictions_*.jsonl (파라미터: {'params.json' if os.path.exists(os.path.join(d, 'params.json')) else '기본값'})")


if __name__ == "__main__":
    main()
