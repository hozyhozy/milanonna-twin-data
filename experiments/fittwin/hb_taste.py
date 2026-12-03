#!/usr/bin/env python3
"""T6 Layer 3 — 사람 × 속성 범주 취향 점수를 계층 베이즈(HB) 모형으로 추정한다 (infer_t6.py 가 불러 씀).

왜 바꿨나 (12/03)
  - 이전 공식 β̂ = (n·본인 평균 + κ·사전값)/(n+κ) 은 '얼마나 남을 따를지(κ=2)'를 우리가 정했고,
    사전값을 Sim(인식 유사도)으로 가중한 닮은 사람의 '취향' 평균으로 잡았다.
    그래서 인식은 같지만 취향이 반대인 사람(로고를 좋아하는 P02)을 따라 P01의 '로고 싫음'(근거 1개)이 뒤집혔다.
  - HB 에서는 '사람마다 취향이 얼마나 다른가(σ_d)'를 데이터에서 추정한다.
    사람들 취향이 비슷한 속성이면 근거가 적은 사람을 전체 평균 쪽으로 많이 당기고, 제각각이면 거의 당기지 않는다.
  - Sim 은 Layer 2(인식 투표)에만 쓰고, Layer 3 에는 쓰지 않는다.

모형
  e_i ~ Normal(β[사람, 속성], σ_e)          의견 하나의 본인 평가 e = 감성 × 방향 (−1, 0, +1)
  β[p, d] = μ_d + σ_d · z[p, d]              비중심 매개화 (표집이 안정적)
  μ_d ~ Normal(0, 0.5)                        속성별 전체 평균 취향 (+ 쪽을 대체로 좋아하나)
  σ_d ~ HalfNormal(0.5)                       속성별 사람 간 퍼짐 (취향이 얼마나 갈리나)
  σ_e ~ HalfNormal(0.5)                       같은 사람 안의 의견 흔들림 (모든 속성 공통)
  z ~ Normal(0, 1)
  → β̂ = β 의 사후 평균. 근거가 없는 사람·속성은 μ_d 근처가 된다.
  → 당기는 정도 κ_d = σ_e² / σ_d² (사후 중앙값). 본인 근거 비중 n/(n+κ_d) 를 확신 c 계산에 쓴다.

정규분포 가정: e 는 −1/0/+1 세 값이지만, β̂ 가 'e 의 평균' 척도(−1 … +1)로 남아야 U = Σ π·m·β̂ 와 θ=0.25 를 그대로 쓸 수 있어 정규를 쓴다.
사람이 적으면(중간 발표 2명) σ_d 는 사전분포의 영향을 크게 받는다 — 결과에 사람 수를 함께 적는다.
"""
import hashlib, json
import numpy as np

_CACHE = {}                                                                     # 같은 자료면 한 번만 적합 (Vonly·Aonly 조건은 O2-HB 와 같은 ev)


def _require_pymc():
    """PyMC 가 없으면 설치 방법을 알려 주고 멈춘다."""
    import importlib.util
    if importlib.util.find_spec("pymc") is not None:                            # 설치돼 있으면 통과
        return True
    raise SystemExit("[멈춤] T6 Layer 3 HB 모형에는 PyMC가 필요합니다.\n"
                     "  VIRTUAL_ENV=.venv-st uv pip install \"pymc>=5.16,<5.21\"\n"
                     "  그다음 .venv-st/bin/python 으로 다시 실행하세요.")


def split_rhat(x):
    """분할 R̂: x = (체인, 표본, ...) → 매개변수마다 R̂. 1.01 근처면 수렴."""
    c, n = x.shape[:2]
    h = n // 2
    s = np.concatenate([x[:, :h], x[:, h:2 * h]], axis=0)                     # 체인을 반으로 나눠 2c개 체인처럼
    W = s.var(axis=1, ddof=1).mean(axis=0)                                     # 체인 안 분산의 평균
    B = h * s.mean(axis=1).var(axis=0, ddof=1)                                 # 체인 사이 분산
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(((h - 1) / h * W + B / h) / W)


def _key(ev, draws, tune, chains, seed):
    """캐시 열쇠: 자료 내용 + 표집 설정."""
    blob = json.dumps({p: {f: v for f, v in sorted(d.items())} for p, d in sorted(ev.items())}, ensure_ascii=False)
    return hashlib.md5(f"{blob}|{draws}|{tune}|{chains}|{seed}".encode()).hexdigest()


def fit_taste(ev, draws=1000, tune=1000, chains=2, seed=0):
    """ev: {사람: {속성 ID: [e, ...]}} → 적합 결과 사전.

    beta:   {(사람, 속성): β̂}       mu: {속성: μ̂}       sigma: {속성: σ̂_d}       kappa: {속성: κ_d}
    sig_e:  σ̂_e                      n: {(사람, 속성): 의견 수}
    rhat_max, divergences, persons, feats, n_obs
    """
    k = _key(ev, draws, tune, chains, seed)
    if k in _CACHE:                                                            # 이미 적합한 자료
        return _CACHE[k]
    persons = sorted(ev)                                                       # 사람 목록
    feats = sorted({f for d in ev.values() for f, v in d.items() if v})        # 의견이 하나라도 있는 속성
    pi_ = {p: i for i, p in enumerate(persons)}                                # 사람 → 번호
    fi_ = {f: j for j, f in enumerate(feats)}                                  # 속성 → 번호
    pidx, fidx, y = [], [], []
    for p, d in ev.items():                                                    # 의견 하나 = 관측 하나
        for f, vals in d.items():
            for e in vals:
                pidx.append(pi_[p]); fidx.append(fi_[f]); y.append(float(e))
    out = {"persons": persons, "feats": feats, "n_obs": len(y),
           "n": {(p, f): len(v) for p, d in ev.items() for f, v in d.items() if v}}
    if not y:                                                                  # 의견이 없으면 모형을 세울 수 없음
        out.update(beta={}, mu={}, sigma={}, kappa={}, sig_e=float("nan"), rhat_max=float("nan"), divergences=0)
        _CACHE[k] = out
        return out
    _require_pymc()
    import pymc as pm
    P, F = len(persons), len(feats)
    pidx, fidx, y = np.array(pidx), np.array(fidx), np.array(y)
    with pm.Model():
        mu = pm.Normal("mu", 0.0, 0.5, shape=F)                                # 속성별 전체 평균 취향
        sigma = pm.HalfNormal("sigma", 0.5, shape=F)                           # 속성별 사람 간 퍼짐
        z = pm.Normal("z", 0.0, 1.0, shape=(P, F))                             # 비중심 매개화
        beta = pm.Deterministic("beta", mu + sigma * z)                        # 사람 × 속성 취향 점수
        sig_e = pm.HalfNormal("sig_e", 0.5)                                    # 같은 사람 안의 흔들림
        pm.Normal("e", mu=beta[pidx, fidx], sigma=sig_e, observed=y)           # 관측: 의견마다 e = 감성 × 방향
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=0.95, random_seed=seed,
                          progressbar=False, compute_convergence_checks=False)
    post = idata.posterior if hasattr(idata, "posterior") else idata["posterior"]
    b = np.asarray(post["beta"].values)                                        # (체인, 표본, P, F)
    s = np.asarray(post["sigma"].values)                                       # (체인, 표본, F)
    se = np.asarray(post["sig_e"].values)                                      # (체인, 표본)
    kap = np.median((se[..., None] ** 2) / np.maximum(s ** 2, 1e-9), axis=(0, 1))   # κ_d = σ_e²/σ_d² (중앙값: 꼬리가 길어서)
    rh = split_rhat(b.reshape(b.shape[0], b.shape[1], -1))                     # β 수렴 점검
    stats = idata.sample_stats if hasattr(idata, "sample_stats") else idata["sample_stats"]
    bm = b.mean(axis=(0, 1))                                                   # β 사후 평균 (P, F)
    out.update(beta={(p, f): float(bm[pi_[p], fi_[f]]) for p in persons for f in feats},
               mu={f: float(v) for f, v in zip(feats, np.asarray(post["mu"].values).mean(axis=(0, 1)))},
               sigma={f: float(v) for f, v in zip(feats, s.mean(axis=(0, 1)))},
               kappa={f: float(v) for f, v in zip(feats, kap)},
               sig_e=float(se.mean()), rhat_max=float(np.nanmax(rh)),
               divergences=int(np.asarray(stats["diverging"].values).sum()))   # 발산한 표본 수 (0이 좋음)
    _CACHE[k] = out
    return out


if __name__ == "__main__":                                                     # 설명용 예시 (덱 Stage 3 예시와 같은 가상 자료)
    ev = {"P01": {"지속성": [1, 1, 1], "눈에 띔": [-1], "소재": [1]},
          "P02": {"지속성": [-1, 0], "눈에 띔": [1], "가격": [1]}}
    r = fit_taste(ev, draws=2000, tune=2000, chains=4)
    print(f"R̂ 최대 {r['rhat_max']:.3f} · 발산 {r['divergences']} · σ_e {r['sig_e']:.2f}")
    for f in r["feats"]:
        print(f"{f}: μ {r['mu'][f]:+.2f} · σ_d {r['sigma'][f]:.2f} · κ {r['kappa'][f]:.2f} · "
              + " · ".join(f"{p} β̂ {r['beta'][(p, f)]:+.2f} (n={r['n'].get((p, f), 0)})" for p in r["persons"]))
