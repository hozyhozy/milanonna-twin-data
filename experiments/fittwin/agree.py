"""사람 코딩 vs 모델 추출 비교에 쓰는 계산 (validate_t6.py · factorial_t6.py 공용).

단위 (Boughanmi et al., 2025 처럼 '리뷰 × 속성' 단위의 일치를 본다)
  발화 × 요소 하나 = 단위 하나. 요소 = 그 층의 목록 전체 (A: 속성 범주, C: 결과 범주, V: Schwartz 19칸,
  연결: 사람이나 모델이 한 번이라도 쓴 A→C · C→V 짝). 값 = 그 발화에 그 요소가 있나(1) 없나(0).
  일치도 = 값이 같은 단위의 비율. 없는 것끼리의 일치가 많아 부풀므로 Krippendorff α(명목, 코더 2)를 함께 본다.
"""
import math
from collections import Counter
import numpy as np


def presence_units(model_sets, gold_sets, utts, layer, universe):
    """→ [(발화, 요소, 모델 0/1, 사람 0/1)]. *_sets: {발화: forms.utt_sets(...) 결과}."""
    out = []
    for u in utts:
        m, g = model_sets.get(u, {}).get(layer, set()), gold_sets.get(u, {}).get(layer, set())
        for k in universe:
            out.append((u, k, int(k in m), int(k in g)))
    return out


def agreement(units):
    return sum(a == b for *_, a, b in units) / len(units) if units else float("nan")


def alpha_nominal(pairs):
    """Krippendorff α (명목 척도, 코더 2명, 빠진 값 없음). pairs = [(코더1 값, 코더2 값)]."""
    pairs = [(a, b) for a, b in pairs]
    if not pairs:
        return float("nan")
    n = 2 * len(pairs)
    cnt = Counter(v for p in pairs for v in p)
    d_o = sum(a != b for a, b in pairs) * 2 / n                      # 관측 불일치 (짝마다 두 번 셈)
    d_e = (n * n - sum(c * c for c in cnt.values())) / (n * (n - 1))   # 기대 불일치
    return 1.0 - d_o / d_e if d_e > 0 else (1.0 if d_o == 0 else float("nan"))


def ks_2samp(x, y):
    """두 표본 KS 검정 (scipy). → (D, p)."""
    from scipy import stats
    if not len(x) or not len(y):
        return float("nan"), float("nan")
    r = stats.ks_2samp(x, y)
    return float(r.statistic), float(r.pvalue)


def jennrich(R1, R2, n1, n2):
    """Jennrich (1970) 두 상관 행렬이 같은지 검정. → (χ², 자유도, p).
    Z = √c · R̄⁻¹ (R1 − R2), c = n1·n2/(n1+n2), R̄ = (n1·R1 + n2·R2)/(n1+n2), S = I + R̄ ∘ R̄⁻¹ (원소 곱)
    χ² = ½ tr(Z²) − dg(Z)ᵀ S⁻¹ dg(Z), 자유도 p(p−1)/2.
    주의: 이 검정은 두 표본이 독립이라고 본다. 같은 발화를 사람·모델이 코딩한 것이라 독립이 아니다 → 기술 지표로만 쓴다."""
    from scipy import stats
    p = R1.shape[0]
    c = n1 * n2 / (n1 + n2)
    Rb = (n1 * R1 + n2 * R2) / (n1 + n2)
    Ri = np.linalg.pinv(Rb)
    Z = math.sqrt(c) * Ri @ (R1 - R2)
    S = np.eye(p) + Rb * Ri
    dz = np.diag(Z)
    chi2 = 0.5 * np.trace(Z @ Z) - dz @ np.linalg.pinv(S) @ dz
    df = p * (p - 1) // 2
    return float(chi2), df, float(stats.chi2.sf(chi2, df))


def corr_of(presence):
    """발화 × 요소 0/1 행렬 → 상관 행렬 (분산 0 열은 호출 전에 뺀다)."""
    return np.corrcoef(np.asarray(presence, dtype=float), rowvar=False)


def logit(y, X, names, iters=50):
    """로지스틱 회귀 (뉴턴법). → [(이름, 계수, 표준오차, z, p)] 또는 None (완전 분리·자료 부족).
    statsmodels 가 없어 직접 계산한다. 절편은 X 에 넣어서 준다."""
    from scipy import stats
    y, X = np.asarray(y, float), np.asarray(X, float)
    if len(set(y)) < 2:
        return None
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    if np.max(np.abs(b)) > 20:                                        # 완전 분리 (계수가 끝없이 커짐)
        return None
    p = 1 / (1 + np.exp(-(X @ b)))
    cov = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    z = np.divide(b, se, out=np.zeros_like(b), where=se > 0)
    return [(nm, float(bb), float(s), float(zz), float(2 * stats.norm.sf(abs(zz)))) for nm, bb, s, zz in zip(names, b, se, z)]
