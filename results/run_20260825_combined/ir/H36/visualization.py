
import numpy as np
import pandas as pd
import altair as alt

# ------------------------------------------------------------------
# Hypothesis:
#   BIC(1-component Gaussian model) - BIC(2-component Gaussian mixture) >= 10
#   over the joint feature space
#   [GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG, GPU_TEMPERATURE_AVG]
#
# i.e. a 2-cluster (bimodal) description of GPU telemetry is decisively
# better than a single-cluster description (BIC difference >= 10).
# ------------------------------------------------------------------

FEATURES = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG", "GPU_TEMPERATURE_AVG"]

# ---------- sample (dataset can be very large) ----------
rng = np.random.default_rng(0)
work = df[FEATURES].dropna()
MAX_N = 20000
if len(work) > MAX_N:
    work = work.iloc[rng.choice(len(work), MAX_N, replace=False)]
X = work.to_numpy(dtype=float)
n, d = X.shape

# standardize for numerical stability of the EM fit
mu_s = X.mean(axis=0)
sd_s = X.std(axis=0)
sd_s[sd_s == 0] = 1.0
Z = (X - mu_s) / sd_s


def _log_gauss(Z, mean, cov):
    """log N(z | mean, cov) with full covariance, ridge-regularized."""
    dd = Z.shape[1]
    cov = cov + 1e-6 * np.eye(dd)
    L = np.linalg.cholesky(cov)
    diff = Z - mean
    sol = np.linalg.solve(L, diff.T).T
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (dd * np.log(2 * np.pi) + logdet + np.sum(sol ** 2, axis=1))


def _logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).ravel()


def fit_gmm(Z, K, n_iter=200, seed=0):
    """EM for a full-covariance Gaussian mixture. Returns (loglik, resp, means)."""
    r = np.random.default_rng(seed)
    nn, dd = Z.shape
    if K == 1:
        mean = Z.mean(axis=0)
        cov = np.cov(Z, rowvar=False)
        ll = _log_gauss(Z, mean, cov).sum()
        return ll, np.ones((nn, 1)), mean.reshape(1, -1)
    # k-means++-ish init from random data points
    idx = r.choice(nn, K, replace=False)
    means = Z[idx].copy()
    covs = np.array([np.cov(Z, rowvar=False) for _ in range(K)])
    weights = np.full(K, 1.0 / K)
    prev_ll = -np.inf
    resp = np.full((nn, K), 1.0 / K)
    for _ in range(n_iter):
        logp = np.column_stack(
            [np.log(weights[k] + 1e-12) + _log_gauss(Z, means[k], covs[k]) for k in range(K)]
        )
        lse = _logsumexp(logp, axis=1)
        ll = lse.sum()
        resp = np.exp(logp - lse[:, None])
        Nk = resp.sum(axis=0) + 1e-10
        weights = Nk / nn
        means = (resp.T @ Z) / Nk[:, None]
        for k in range(K):
            diff = Z - means[k]
            covs[k] = (resp[:, k][:, None] * diff).T @ diff / Nk[k]
        if np.abs(ll - prev_ll) < 1e-6 * np.abs(ll):
            prev_ll = ll
            break
        prev_ll = ll
    return prev_ll, resp, means


def n_params(K, d):
    # means + full covariances + mixing weights
    return K * d + K * d * (d + 1) / 2 + (K - 1)


# ---------- fit K=1 and K=2, take best of several restarts for K=2 ----------
ll1, resp1, means1 = fit_gmm(Z, 1)
best = None
for s in range(5):
    ll2_s, resp2_s, means2_s = fit_gmm(Z, 2, seed=s)
    if best is None or ll2_s > best[0]:
        best = (ll2_s, resp2_s, means2_s)
ll2, resp2, means2 = best

bic1 = n_params(1, d) * np.log(n) - 2 * ll1
bic2 = n_params(2, d) * np.log(n) - 2 * ll2
delta = bic1 - bic2  # hypothesis: >= 10

# ---------- Panel A data: BIC values and the decision ----------
bic_df = pd.DataFrame(
    {
        "Model": ["1 component (unimodal)", "2 components (mixture)"],
        "BIC": [bic1, bic2],
    }
)

# ---------- Panel B data: observed structure with fitted cluster assignment ----------
labels = resp2.argmax(axis=1)
# order clusters by mean utilization so labels are stable/interpretable
order = np.argsort(means2[:, 0])
remap = {int(order[0]): "Component 1 (low)", int(order[1]): "Component 2 (high)"}
scatter_df = work.copy()
scatter_df["Component"] = [remap[int(l)] for l in labels]
scatter_df["Assignment_confidence"] = resp2.max(axis=1)
if len(scatter_df) > 5000:
    scatter_df = scatter_df.sample(5000, random_state=1)

centers = pd.DataFrame(means2 * sd_s + mu_s, columns=FEATURES)
centers["Component"] = [remap[i] for i in range(2)]

verdict = (
    "SUPPORTED: ΔBIC = {:.1f} ≥ 10".format(delta)
    if delta >= 10
    else "NOT SUPPORTED: ΔBIC = {:.1f} < 10".format(delta)
)

# ---------- Panel A chart: BIC comparison + Δ vs threshold ----------
bars = (
    alt.Chart(bic_df)
    .mark_bar()
    .encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("BIC:Q", title="BIC (lower = better)", scale=alt.Scale(zero=False)),
        color=alt.Color("Model:N", legend=None,
                        scale=alt.Scale(range=["#9e9e9e", "#1f77b4"])),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("BIC:Q", format=".1f")],
    )
    .properties(width=220, height=260, title="BIC: 1 component vs 2 components")
)

delta_df = pd.DataFrame(
    {"label": ["ΔBIC = BIC(1) − BIC(2)"], "delta": [delta], "threshold": [10.0]}
)
delta_bar = (
    alt.Chart(delta_df)
    .mark_bar(color="#2ca02c" if delta >= 10 else "#d62728")
    .encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("delta:Q", title="ΔBIC (evidence for 2 components)"),
        tooltip=[alt.Tooltip("delta:Q", title="ΔBIC", format=".1f")],
    )
    .properties(width=180, height=260, title=verdict)
)
thresh_rule = (
    alt.Chart(pd.DataFrame({"y": [10.0]}))
    .mark_rule(color="black", strokeDash=[6, 4])
    .encode(y="y:Q")
)
thresh_text = (
    alt.Chart(pd.DataFrame({"y": [10.0], "t": ["decisive threshold = 10"]}))
    .mark_text(align="left", dx=-80, dy=-8, fontSize=10)
    .encode(y="y:Q", text="t:N")
)

panel_a = bars | (delta_bar + thresh_rule + thresh_text)

# ---------- Panel B chart: the two-component structure in the data ----------
pts = (
    alt.Chart(scatter_df)
    .mark_point(filled=True, size=18, opacity=0.35)
    .encode(
        x=alt.X("GPU_UTILIZATION_AVG:Q", title="GPU utilization avg (%)"),
        y=alt.Y("GPU_POWER_USAGE_AVG:Q", title="GPU power usage avg (W)"),
        color=alt.Color("Component:N", title="Fitted component",
                        scale=alt.Scale(range=["#1f77b4", "#ff7f0e"])),
        size=alt.Size("GPU_TEMPERATURE_AVG:Q", title="Temp avg (C)",
                      scale=alt.Scale(range=[5, 90])),
        tooltip=[
            alt.Tooltip("GPU_UTILIZATION_AVG:Q", format=".1f"),
            alt.Tooltip("GPU_POWER_USAGE_AVG:Q", format=".1f"),
            alt.Tooltip("GPU_TEMPERATURE_AVG:Q", format=".1f"),
            alt.Tooltip("Component:N"),
            alt.Tooltip("Assignment_confidence:Q", format=".2f"),
        ],
    )
    .properties(width=420, height=300,
                title="Observed telemetry with 2-component assignment (X = component means)")
)
center_marks = (
    alt.Chart(centers)
    .mark_point(shape="cross", size=350, filled=False, strokeWidth=4, color="black")
    .encode(
        x="GPU_UTILIZATION_AVG:Q",
        y="GPU_POWER_USAGE_AVG:Q",
        tooltip=[
            alt.Tooltip("Component:N"),
            alt.Tooltip("GPU_UTILIZATION_AVG:Q", title="mean util", format=".1f"),
            alt.Tooltip("GPU_POWER_USAGE_AVG:Q", title="mean power", format=".1f"),
            alt.Tooltip("GPU_TEMPERATURE_AVG:Q", title="mean temp", format=".1f"),
        ],
    )
)

panel_b = pts + center_marks

chart = (
    alt.vconcat(panel_a, panel_b)
    .properties(
        title=alt.TitleParams(
            text="Is GPU telemetry better described by two Gaussian components than one?",
            subtitle=[
                "Features: GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG, GPU_TEMPERATURE_AVG"
                "  |  n = {:,} sampled rows".format(n),
                "Hypothesis: BIC(1-component) − BIC(2-component) ≥ 10",
            ],
            anchor="start",
        )
    )
    .resolve_scale(color="independent")
)
