"""H2f 판단 구조 비교용 — 순서형 로짓 계층 모형 (베이지안, PyMC).

덱 Figure 7: "Holdout 비협찬 입장 → 특징별 점수 (순서형 로짓, 인플루언서 10명 계층 모형)".
실제 인플루언서 점수와 트윈 점수에 **같은 모형**을 써서 비교한다.

모형 (언급 i, 사람 p = p[i], 브랜드 특징 x_i ∈ {0,1}^K, 입장 y_i ∈ {거절 0, 조건부 1, 지지 2})
  호감 점수   η_i = α_p + Σ_a β_{p,a} · x_{i,a}
  관측        P(y_i ≤ 거절)   = logistic(τ1 − η_i)
              P(y_i ≤ 조건부) = logistic(τ2 − η_i)          (τ1 < τ2: 두 문턱을 데이터에서 추정 → 간격이 달라도 됨)
  계층        β_{p,a} = μ_a + σ_a · z_{p,a},   z ~ N(0,1)    (사람별 차이가 얼마나 퍼졌는지 σ_a를 데이터에서 추정 →
                                                             자료가 적은 사람은 자동으로 전체 평균 μ_a 쪽으로 당겨짐)
              α_p = σ_α · z_α,p                             (사람마다 전반적으로 후한지·박한지)
  사전분포    μ_a ~ N(0, 1), σ_a ~ HalfNormal(0.5), σ_α ~ HalfNormal(1), τ ~ N((−1, 1), 2) 순서 제약
              σ_a 사전분포를 좁게(0.5) 둔 이유: 10명 × 특징 6개 = 사람별 차이 60개를 언급 100여 개로 추정하므로
              사람별 차이를 과하게 키우지 않게 하려는 것 (추론에 따른 선택 — 민감도 분석 대상)
  출력        특징별 점수 = β_{p,a}의 사후 평균, 수렴 점검(R̂ 최댓값, 발산 수)

설치 (.venv-st, numpy<2 와 맞는 범위):
  VIRTUAL_ENV=.venv-st uv pip install "pymc>=5.16,<5.21"
"""
import numpy as np


def _require_pymc():
    import importlib.util
    if importlib.util.find_spec("pymc") is not None:              # 설치돼 있으면 통과
        return True
    raise SystemExit("[멈춤] H2f 순서형 로짓에는 PyMC가 필요합니다.\n"
                     "  VIRTUAL_ENV=.venv-st uv pip install \"pymc>=5.16,<5.21\"\n"
                     "  (예전 선형 근사로 돌리려면 eval2.py --h2f-model linear)")


def split_rhat(x):
    """분할 R̂ (Gelman et al.): x = (체인, 표본, ...) → 매개변수마다 R̂. 1.01 근처면 수렴."""
    c, n = x.shape[:2]
    h = n // 2
    s = np.concatenate([x[:, :h], x[:, h:2 * h]], axis=0)          # 체인을 반으로 나눠 2c개 체인처럼
    chain_mean = s.mean(axis=1)                                    # 체인별 평균
    W = s.var(axis=1, ddof=1).mean(axis=0)                         # 체인 안 분산의 평균
    B = h * chain_mean.var(axis=0, ddof=1)                         # 체인 사이 분산
    var_hat = (h - 1) / h * W + B / h
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(var_hat / W)


def fit(X, y, pidx, n_persons, draws=1000, tune=1000, chains=2, seed=0):
    """X: (n, K) 0/1, y: (n,) 0/1/2, pidx: (n,) 사람 번호 → {beta (P,K), mu (K,), cut (2,), rhat_max, divergences}."""
    _require_pymc()
    import pymc as pm
    X = np.asarray(X, dtype=float)                                 # 특징 0/1 행렬
    y = np.asarray(y, dtype=int)                                   # 거절 0 / 조건부 1 / 지지 2
    pidx = np.asarray(pidx, dtype=int)                             # 각 언급의 사람 번호
    K = X.shape[1]
    with pm.Model():
        mu = pm.Normal("mu", 0.0, 1.0, shape=K)                    # 특징별 전체 평균 점수
        sigma = pm.HalfNormal("sigma", 0.5, shape=K)               # 특징별 사람 간 퍼짐
        z = pm.Normal("z", 0.0, 1.0, shape=(n_persons, K))         # 비중심 매개화 (표집이 안정적)
        beta = pm.Deterministic("beta", mu + sigma * z)            # 사람 × 특징 점수
        sig_a = pm.HalfNormal("sig_a", 1.0)                        # 사람별 전반적 후함의 퍼짐
        za = pm.Normal("za", 0.0, 1.0, shape=n_persons)
        alpha = sig_a * za                                         # 사람별 절편
        eta = alpha[pidx] + (X * beta[pidx]).sum(axis=1)           # 언급별 호감 점수
        cut = pm.Normal("cut", mu=np.array([-1.0, 1.0]), sigma=2.0, shape=2,
                        transform=pm.distributions.transforms.ordered, initval=np.array([-1.0, 1.0]))   # τ1 < τ2
        pm.OrderedLogistic("y", eta=eta, cutpoints=cut, observed=y)
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=0.9, random_seed=seed,
                          progressbar=False, compute_convergence_checks=False)
    post = idata.posterior if hasattr(idata, "posterior") else idata["posterior"]
    b = np.asarray(post["beta"].values)                            # (체인, 표본, P, K)
    rh = split_rhat(b.reshape(b.shape[0], b.shape[1], -1))
    stats = idata.sample_stats if hasattr(idata, "sample_stats") else idata["sample_stats"]
    div = int(np.asarray(stats["diverging"].values).sum())         # 발산한 표본 수 (0이 좋음)
    return {"beta": b.mean(axis=(0, 1)), "mu": np.asarray(post["mu"].values).mean(axis=(0, 1)),
            "cut": np.asarray(post["cut"].values).mean(axis=(0, 1)), "rhat_max": float(np.nanmax(rh)), "divergences": div}
