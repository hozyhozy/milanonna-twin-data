"""사람별 요약값 — Layer 1·3과 T7 일치도가 함께 쓰는 계산 (덱 Figure 5).

  value_profile(P)   Schwartz 가치 분포 (v3: 19칸, 또는 상위 4묶음). 예전 10칸 이름은 호환표로 하위 가치에 나눠 담는다.
                     signed=True: 상자마다 (찬반 점수 × 가치 효과)를 더함 (어떤 가치를 편드나; T7 일치도)
                     signed=False: 가치 언급만 셈, 찬반·효과 무관 (어떤 가치로 물건을 보나; T6 Layer 1). 추론된 가치는 0.5배
  c_profile(P)       v3: 결과(C) 범주 언급 분포 — 어떤 결과를 생각하며 물건을 보나 (T6 Layer 1 S_C). 방향·감성 무관
  ac_vector(상자)     v3: 상자 하나의 A 속성 범주 + C 결과 범주 언급 벡터 (T6 Layer 2 A·C 관련도)
  feature_set(P)     본인이 언급한 공유 A·C 클래스 집합 (S_AC, 예전 파일럿 판)
  beta_hat(P, a)     특징 a에 대한 본인 점수 (예전 파일럿 판)
"""
from collections import defaultdict
import numpy as np
from ftcommon import VALUES19, HIGHER4, value_axes          # v3: Schwartz 19칸과 상위 4묶음

VALUES = list(VALUES19)                                      # 가치 벡터의 기본 축 순서 (v3: 19칸, T7·관계도 보기도 같은 축)
EFFECT_SIGN = {"지킴": 1.0, "해침": -1.0}


def value_axes_for(level="19"):
    """가치 벡터의 축 이름 목록. level "19" = 19칸, "4" = 상위 4묶음 (경계 가치 쾌락·체면·겸손은 넣지 않음)."""
    return list(HIGHER4) if str(level) == "4" else list(VALUES19)


def _to_level(name19, level):
    """19칸 이름 → 그 단위의 축 이름 (4묶음이면 묶음 이름, 경계 가치면 None)."""
    if str(level) != "4":
        return name19
    for g, members in HIGHER4.items():                       # 이 가치가 들어 있는 상위 묶음
        if name19 in members:
            return g
    return None                                              # 경계 가치 → 4묶음 계산에서 뺌


def by_person(boxes):
    """상자 목록 → {사람: [상자]}."""
    out = defaultdict(list)
    for b in boxes:
        out[b["holder"]].append(b)
    return out


def value_profile(bs, infer_w=0.5, signed=True, level="19"):
    """가치 분포 벡터 (길이 19, level "4" 면 4).
    signed=True  (T7): 찬성 × 지킴 → +, 반대 × 지킴 → − (그 가치를 지키는 대상을 싫어함) = 어떤 가치를 편드나
    signed=False (T6 Layer 1): 찬반·효과를 보지 않고 가치 언급만 셈 = 어떤 가치를 기준으로 물건을 보나"""
    axes = value_axes_for(level)
    idx = {a: i for i, a in enumerate(axes)}                 # 축 이름 → 번호
    v = np.zeros(len(axes))
    for b in bs:
        if not b["V"] or (signed and b["score"] is None):    # 부호 없는 셈은 찬반이 없어도 됨
            continue
        w = infer_w if (b.get("V_evidence") or "").startswith("추론") else 1.0   # 추론된 가치는 덜 셈
        sign = 1.0
        if signed:
            pol = b["score"] if b["score"] != 0 else 0.5                          # 조건부 지지도 약한 +로
            sign = pol * EFFECT_SIGN.get(b.get("V_effect"), 1.0)                  # 해치는 대상이면 부호 반대
        for x in b["V"]:                                     # 상자의 가치 칸 (1–2개)
            for name19, share in value_axes(x):              # 19칸 이름 또는 예전 10칸 이름 → 19칸
                ax = _to_level(name19, level)
                if ax in idx:
                    v[idx[ax]] += w * sign * share / len(b["V"])   # 칸이 둘이면 나눠 담음
    return v


def c_profile(bs, c_index):
    """결과(C) 범주 언급 분포 (v3 Layer 1 S_C). c_index: 결과 범주 ID → 번호.
    방향(+/−)·감성은 보지 않는다 — '날씬해 보인다'와 '뚱뚱해 보인다'는 둘 다 체형 인상이라는 같은 결과를 기준으로 본 것."""
    v = np.zeros(len(c_index))
    for b in bs:
        for o in b.get("opinions") or []:
            if o.get("C_cat") in c_index:
                v[c_index[o["C_cat"]]] += 1.0
    return v


def ac_vector(b, a_index, c_index):
    """상자 하나의 A 속성 범주 + C 결과 범주 언급 벡터 (v3 Layer 2). 앞쪽은 A, 뒤쪽은 C."""
    v = np.zeros(len(a_index) + len(c_index))
    for o in b.get("opinions") or []:
        if o.get("cat") in a_index:
            v[a_index[o["cat"]]] += 1.0
        if o.get("C_cat") in c_index:
            v[len(a_index) + c_index[o["C_cat"]]] += 1.0
    return v


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0           # 한쪽이 0벡터면 0


def feature_set(bs, shared):
    """본인이 쓴 A·C 클래스 중 공유(2명 이상) 클래스만 — S_AC 계산용 (예전 파일럿 판)."""
    return {b[k] for b in bs for k in ("A", "C") if b[k] and b[k] in shared}


def beta_hat(bs, kappa, link=True):
    """특징별 본인 점수 {A 클래스: β̂} (예전 파일럿 판). 상자 수 n이 적을수록 본인 전체 평균(prior)으로 당김:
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
