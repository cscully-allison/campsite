
import numpy as np
import pandas as pd
import altair as alt

# ---------------------------------------------------------------
# Data prep: standardized 3-D feature space
# ---------------------------------------------------------------
cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG", "GPU_TEMPERATURE_AVG"]
d = df[cols].dropna()

# subsample for tractable EM on a very large table (deterministic)
MAX_N = 200000
rng = np.random.default_rng(0)
if len(d) > MAX_N:
    idx = rng.choice(len(d), MAX_N, replace=False)
    d = d.iloc[np.sort(idx)]

X = d.to_numpy(dtype=float)
X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)   # standardize
n, p = X.shape


# ---------------------------------------------------------------
# Log-likelihoods
# ---------------------------------------------------------------
def mvn_logpdf(X, mu, cov):
    cov = cov + 1e-6 * np.eye(cov.shape[0])
    L = np.linalg.cholesky(cov)
    diff = np.linalg.solve(L, (X - mu).T)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (p * np.log(2 * np.pi) + logdet + np.sum(diff ** 2, axis=0))


def bic(loglik, k_params, n):
    return k_params * np.log(n) - 2.0 * loglik


# --- 1-component model (closed form MLE) ---
mu1 = X.mean(axis=0)
cov1 = np.cov(X.T, bias=True)
ll1 = mvn_logpdf(X, mu1, cov1).sum()
k1 = p + p * (p + 1) / 2                      # mean + full covariance
bic1 = bic(ll1, k1, n)


# --- 2-component Gaussian mixture via EM (full covariances) ---
def fit_gmm(X, K, n_iter=300, tol=1e-7, seed=0):
    rng = np.random.default_rng(seed)
    n, p = X.shape
    # k-means-ish init: random distinct points as means
    means = X[rng.choice(n, K, replace=False)].copy()
    covs = np.array([np.cov(X.T, bias=True) for _ in range(K)])
    weights = np.full(K, 1.0 / K)
    prev_ll = -np.inf
    for _ in range(n_iter):
        # E-step
        logp = np.column_stack([np.log(weights[k]) + mvn_logpdf(X, means[k], covs[k])
                                for k in range(K)])
        m = logp.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logp - m).sum(axis=1))
        resp = np.exp(logp - lse[:, None])
        ll = lse.sum()
        # M-step
        Nk = resp.sum(axis=0) + 1e-10
        weights = Nk / n
        means = (resp.T @ X) / Nk[:, None]
        for k in range(K):
            diff = X - means[k]
            covs[k] = (resp[:, k][:, None] * diff).T @ diff / Nk[k]
        if np.abs(ll - prev_ll) < tol * np.abs(ll):
            prev_ll = ll
            break
        prev_ll = ll
    return prev_ll, weights, means, covs, resp


# multiple restarts, keep best log-likelihood
best = None
for s in range(5):
    res = fit_gmm(X, 2, seed=s)
    if best is None or res[0] > best[0]:
        best = res
ll2, w2, mu2, cov2, resp2 = best

k2 = 2 * p + 2 * (p * (p + 1) / 2) + 1        # means + covs + 1 free weight
bic2 = bic(ll2, k2, n)

delta = bic1 - bic2                            # positive => 2-comp better
supported = bool(delta >= 10)

# ---------------------------------------------------------------
# Chart data
# ---------------------------------------------------------------
res_df = pd.DataFrame({
    "Model": ["1-component Gaussian", "2-component Gaussian mixture"],
    "BIC": [bic1, bic2],
    "LogLikelihood": [ll1, ll2],
    "n_parameters": [k1, k2],
})
res_df["BIC_label"] = res_df["BIC"].map(lambda v: f"{v:,.0f}")
res_df["n_samples"] = n

verdict = (f"ΔBIC (1-comp − 2-comp) = {delta:,.0f}  →  "
           f"{'SUPPORTED' if supported else 'NOT SUPPORTED'} (threshold ≥ 10);  n = {n:,}")

base = alt.Chart(res_df)

bars = base.mark_bar().encode(
    x=alt.X("Model:N", title=None, sort=["1-component Gaussian", "2-component Gaussian mixture"],
            axis=alt.Axis(labelAngle=0)),
    y=alt.Y("BIC:Q", title="BIC (lower is better)",
            scale=alt.Scale(zero=False, padding=20)),
    color=alt.Color("Model:N", legend=None,
                    scale=alt.Scale(range=["#9ecae1", "#3182bd"])),
    tooltip=["Model:N", alt.Tooltip("BIC:Q", format=",.1f"),
             alt.Tooltip("LogLikelihood:Q", format=",.1f"),
             alt.Tooltip("n_parameters:Q"), alt.Tooltip("n_samples:Q", format=",")]
)

labels = base.mark_text(dy=-8, fontSize=12).encode(
    x=alt.X("Model:N", sort=["1-component Gaussian", "2-component Gaussian mixture"]),
    y=alt.Y("BIC:Q"),
    text=alt.Text("BIC_label:N")
)

annot = alt.Chart(pd.DataFrame({"txt": [verdict]})).mark_text(
    align="left", fontSize=13, fontWeight="bold",
    color="#d62728" if not supported else "#2ca02c"
).encode(
    x=alt.value(5), y=alt.value(-10), text="txt:N"
)

chart = (bars + labels + annot).properties(
    width=340, height=320,
    title="Two-component Gaussian mixture vs. single Gaussian on standardized "
          "GPU utilization, power, and temperature"
)
