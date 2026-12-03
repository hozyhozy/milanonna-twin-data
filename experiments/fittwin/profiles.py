"""사람별 요약값 — Layer 1·3과 T7 일치도가 함께 쓰는 계산 (덱 Figure 5).

  value_profile(P)   Schwartz 가치 분포. signed=True: 상자마다 (찬반 점수 × 가치 효과)를 더함 (어떤 가치를 편드나; T7 일치도)
                     signed=False: 가치 언급만 셈, 찬반·효과 무관 (어떤 가치로 물건을 보나; T6 Layer 1). 추론된 가치는 0.5배
  feature_set(P)     본인이 언급한 공유 A·C 클래스 집합 (S_AC)
  beta_hat(P, a)     특징 a에 대한 본인 점수: 본인 상자의 찬반 평균을 사람 평균 쪽으로 당긴 값 (Layer 3)
"""
from collections import defaultdict
import numpy as np
from common import SCHWARTZ                                        # Schwartz 10칸 이름

VALUES = list(SCHWARTZ)                                            # 가치 벡터의 축 순서
EFFECT_SIGN = {"지킴": 1.0, "해침": -1.0}


def by_person(boxes):
    """상자 목록 → {사람: [상자]}."""
    out = defaultdict(list)
    for b in boxes:
        out[b["holder"]].append(b)
    return out


def value_profile(bs, infer_w=0.5, signed=True):
    """가치 분포 벡터 (길이 10).
    signed=True  (기본, T7): 찬성 × 지킴 → +, 반대 × 지킴 → − (그 가치를 지키는 대상을 싫어함) = 어떤 가치를 편드나
    signed=False (T6 Layer 1, 12/03): 찬반·효과를 보지 않고 가치 언급만 셈 = 어떤 가치를 기준으로 물건을 보나
                 (Sim 은 인식을 빌릴 상대를 고르는 데만 쓰므로 취향(찬반)을 넣지 않는다)"""
    v = np.zeros(len(VALUES))
    for b in bs:
        if not b["V"] or (signed and b["score"] is None):                  # 부호 없는 셈은 찬반이 없어도 됨
            continue
        w = infer_w if (b.get("V_evidence") or "").startswith("추론") else 1.0   # 추론된 가치는 덜 셈
        if not signed:                                                     # 가치 언급만: 근거 가중만 더함
            for x in b["V"]:
                if x in VALUES:
                    v[VALUES.index(x)] += w / len(b["V"])                  # 칸이 둘이면 나눠 담음
            continue
        sign = EFFECT_SIGN.get(b.get("V_effect"), 1.0)                         # 해치는 대상이면 부호 반대
        pol = b["score"] if b["score"] != 0 else 0.5                          # 조건부 지지도 약한 +로 (가치 언급 자체는 관심)
        for x in b["V"]:
            if x in VALUES:
                v[VALUES.index(x)] += w * pol * sign / len(b["V"])            # 칸이 둘이면 나눠 담음
    return v


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0           # 한쪽이 0벡터면 0


def feature_set(bs, shared):
    """본인이 쓴 A·C 클래스 중 공유(2명 이상) 클래스만 — S_AC 계산용."""
    return {b[k] for b in bs for k in ("A", "C") if b[k] and b[k] in shared}


def beta_hat(bs, kappa, link=True):
    """특징별 본인 점수 {A 클래스: β̂}. 상자 수 n이 적을수록 본인 전체 평균(prior)으로 당김:
        β̂ = (n·평균 + κ·prior) / (n + κ)
    link=False (O1-list, 사슬 연결 제거): 특징과 찬반의 연결을 끊고, 언급한 특징이면 모두 본인 평균 점수를 줌."""
    scores = [b["score"] for b in bs if b["score"] is not None]
    prior = float(np.mean(scores)) if scores else 0.0                         # 이 사람의 평균 찬반
    acc = defaultdict(list)
    for b in bs:
        if b["A"] and b["score"] is not None:
            acc[b["A"]].append(b["score"])                                    # 특징별로 본인 찬반을 모음
    if not link:
        return {a: prior for a in acc}, prior                                 # 연결 없이 '언급했다'만 남김
    return {a: (len(v) * float(np.mean(v)) + kappa * prior) / (len(v) + kappa) for a, v in acc.items()}, prior
