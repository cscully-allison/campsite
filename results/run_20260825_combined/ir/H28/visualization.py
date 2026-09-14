
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ------------------------------------------------------------------
# Data: log1p(RUNTIME_SECONDS) for jobs with a valid runtime
# ------------------------------------------------------------------
rt = pd.to_numeric(df["RUNTIME_SECONDS"], errors="coerce")
rt = rt[np.isfinite(rt) & (rt >= 0)]
x = np.log1p(rt.to_numpy(dtype=float))
n = x.size

# subsample for speed/stability of EM if extremely large (keep it deterministic)
rng = np.random.default_rng(0)
MAX_N = 200000
if n > MAX_N:
    x_fit = rng.choice(x, size=MAX_N, replace=False)
else:
    x_fit = x
n_fit = x_fit.size


def norm_pdf(v, mu, sd):
    sd = max(sd, 1e-6)
    return np.exp(-0.5 * ((v - mu) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))


# ------------------------------------------------------------------
# Model 1: one-component lognormal  ==  single Normal on log1p scale
# ------------------------------------------------------------------
mu1 = float(np.mean(x_fit))
sd1 = float(np.std(x_fit))
ll1 = float(np.sum(np.log(np.clip(norm_pdf(x_fit, mu1, sd1), 1e-300, None))))
k1 = 2
bic_lognormal = k1 * np.log(n_fit) - 2.0 * ll1

# ------------------------------------------------------------------
# Model 2: two-component Normal mixture on log1p scale (EM)
# ------------------------------------------------------------------
q1, q3 = np.percentile(x_fit, [25, 75])
mu = np.array([q1, q3], dtype=float)
sd = np.array([sd1, sd1], dtype=float)
w = np.array([0.5, 0.5], dtype=float)

ll2 = -np.inf
for _ in range(500):
    dens = np.vstack([w[j] * norm_pdf(x_fit, mu[j], sd[j]) for j in range(2)])
    tot = np.clip(dens.sum(axis=0), 1e-300, None)
    new_ll = float(np.sum(np.log(tot)))
    r = dens / tot
    nk = np.clip(r.sum(axis=1), 1e-10, None)
    w = nk / n_fit
    mu = (r * x_fit).sum(axis=1) / nk
    sd = np.sqrt(np.clip((r * (x_fit - mu[:, None]) ** 2).sum(axis=1) / nk, 1e-12, None))
    if np.isfinite(ll2) and abs(new_ll - ll2) < 1e-6 * abs(ll2):
        ll2 = new_ll
        break
    ll2 = new_ll

k2 = 5  # 2 means + 2 sds + 1 mixing weight
bic_mixture = k2 * np.log(n_fit) - 2.0 * ll2

delta_bic = bic_lognormal - bic_mixture
supported = bool(delta_bic >= 10)

# ------------------------------------------------------------------
# Empirical density (histogram) + fitted model densities
# ------------------------------------------------------------------
lo, hi = float(np.min(x)), float(np.max(x))
edges = np.linspace(lo, hi, 81)
counts, _ = np.histogram(x, bins=edges)
width = edges[1] - edges[0]
hist_df = pd.DataFrame({
    "log1p_runtime_lo": edges[:-1],
    "log1p_runtime_hi": edges[1:],
    "density": counts / (counts.sum() * width),
})

grid = np.linspace(lo, hi, 400)
comp1 = w[0] * norm_pdf(grid, mu[0], sd[0])
comp2 = w[1] * norm_pdf(grid, mu[1], sd[1])
curves = pd.concat([
    pd.DataFrame({"log1p_runtime": grid, "density": norm_pdf(grid, mu1, sd1),
                  "model": "1-component lognormal"}),
    pd.DataFrame({"log1p_runtime": grid, "density": comp1 + comp2,
                  "model": "2-component mixture"}),
    pd.DataFrame({"log1p_runtime": grid, "density": comp1,
                  "model": "mixture component 1"}),
    pd.DataFrame({"log1p_runtime": grid, "density": comp2,
                  "model": "mixture component 2"}),
], ignore_index=True)

hist = alt.Chart(hist_df).mark_bar(color="#cfd8dc").encode(
    x=alt.X("log1p_runtime_lo:Q", title="log1p(RUNTIME_SECONDS)"),
    x2="log1p_runtime_hi:Q",
    y=alt.Y("density:Q", title="Density"),
    tooltip=[alt.Tooltip("log1p_runtime_lo:Q", format=".2f"),
             alt.Tooltip("density:Q", format=".4f")],
)

lines = alt.Chart(curves).mark_line().encode(
    x="log1p_runtime:Q",
    y="density:Q",
    color=alt.Color("model:N", title="Fitted model",
                    scale=alt.Scale(
                        domain=["1-component lognormal", "2-component mixture",
                                "mixture component 1", "mixture component 2"],
                        range=["#d62728", "#1f77b4", "#7fb3d5", "#7fb3d5"])),
    detail="model:N",
    opacity=alt.condition(
        alt.datum.model == "1-component lognormal", alt.value(1.0), alt.value(0.9)),
    tooltip=[alt.Tooltip("model:N"), alt.Tooltip("density:Q", format=".4f")],
)

left = (hist + lines).properties(
    width=520, height=300,
    title="RUNTIME_SECONDS on log1p scale: 1-component lognormal vs 2-component mixture",
)

# ------------------------------------------------------------------
# BIC comparison panel with the ΔBIC >= 10 decision threshold
# ------------------------------------------------------------------
bic_df = pd.DataFrame({
    "model": ["1-component lognormal", "2-component mixture"],
    "BIC": [bic_lognormal, bic_mixture],
})
bic_df["BIC_minus_best"] = bic_df["BIC"] - bic_df["BIC"].min()

bic_bars = alt.Chart(bic_df).mark_bar().encode(
    x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=-20)),
    y=alt.Y("BIC_minus_best:Q", title="BIC - min(BIC)  (lower is better)"),
    color=alt.Color("model:N", legend=None,
                    scale=alt.Scale(
                        domain=["1-component lognormal", "2-component mixture"],
                        range=["#d62728", "#1f77b4"])),
    tooltip=[alt.Tooltip("model:N"), alt.Tooltip("BIC:Q", format=".1f"),
             alt.Tooltip("BIC_minus_best:Q", format=".1f")],
)

thresh = alt.Chart(pd.DataFrame({"y": [10.0]})).mark_rule(
    color="black", strokeDash=[5, 4]).encode(y="y:Q")

thresh_lbl = alt.Chart(pd.DataFrame({
    "y": [10.0], "label": ["ΔBIC = 10 (strong-evidence threshold)"]
})).mark_text(align="left", dx=-95, dy=-8, fontSize=10).encode(
    y="y:Q", text="label:N")

verdict_txt = (
    f"ΔBIC = BIC(lognormal) - BIC(mixture) = {delta_bic:,.1f}  →  "
    f"{'SUPPORTED' if supported else 'NOT SUPPORTED'} (need ≥ 10)"
)
verdict = alt.Chart(pd.DataFrame({"t": [verdict_txt]})).mark_text(
    align="center", fontSize=12, fontWeight="bold",
    color="#2e7d32" if supported else "#b71c1c"
).encode(text="t:N")

right = alt.layer(bic_bars, thresh, thresh_lbl).properties(
    width=220, height=300, title="Model selection by BIC")

chart = alt.vconcat(
    alt.hconcat(left, right).resolve_scale(color="independent"),
    verdict,
).properties(
    title=f"Is job runtime bimodal? n = {n_fit:,} jobs used for fitting"
)
