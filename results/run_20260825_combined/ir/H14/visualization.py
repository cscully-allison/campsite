import numpy as np
import pandas as pd
import altair as alt
import scipy
from scipy import stats as _sps  # noqa: F401  (only used if available)

# ---- Prepare data: jobs with NODES_REQUESTED > 0 ----
d = df[["NODES_REQUESTED", "RUNTIME_SECONDS"]].dropna()
d = d[(d["NODES_REQUESTED"] > 0) & (d["RUNTIME_SECONDS"] >= 0)].copy()

d["log_nodes"] = np.log1p(d["NODES_REQUESTED"])
d["log_runtime"] = np.log1p(d["RUNTIME_SECONDS"])

n = len(d)

# ---- Spearman correlation via ranks (Pearson on ranks) + asymptotic test ----
rank_x = d["log_nodes"].rank()
rank_y = d["log_runtime"].rank()
rho = float(np.corrcoef(rank_x, rank_y)[0, 1])

# Asymptotic t-based p-value for Spearman's rho (two-sided)
if n > 2 and abs(rho) < 1.0:
    t_stat = rho * np.sqrt((n - 2) / (1 - rho ** 2))
    # two-sided p-value from the normal approximation of the t distribution
    # (df is enormous here, so normal approx is essentially exact)
    from statsmodels.stats.weightstats import _zstat_generic  # noqa
    z = t_stat
    p_value = float(2 * 0.5 * scipy.special.erfc(abs(z) / np.sqrt(2)))
else:
    t_stat = np.nan
    p_value = np.nan

# Fisher z 95% CI for rho
se = 1.0 / np.sqrt(n - 3)
zr = np.arctanh(rho)
rho_lo = float(np.tanh(zr - 1.96 * se))
rho_hi = float(np.tanh(zr + 1.96 * se))

significant = bool((p_value < 0.01) and (rho > 0))

# ---- Bin the (rank-relevant) data for a readable 2D density ----
nbins = 40
d["x_bin"] = pd.cut(d["log_nodes"], bins=nbins)
d["y_bin"] = pd.cut(d["log_runtime"], bins=nbins)

grid = (
    d.groupby(["x_bin", "y_bin"], observed=True)
    .size()
    .reset_index(name="n_jobs")
)
grid["log_nodes_lo"] = grid["x_bin"].apply(lambda i: float(i.left)).astype(float)
grid["log_nodes_hi"] = grid["x_bin"].apply(lambda i: float(i.right)).astype(float)
grid["log_runtime_lo"] = grid["y_bin"].apply(lambda i: float(i.left)).astype(float)
grid["log_runtime_hi"] = grid["y_bin"].apply(lambda i: float(i.right)).astype(float)
grid = grid[
    ["log_nodes_lo", "log_nodes_hi", "log_runtime_lo", "log_runtime_hi", "n_jobs"]
]
grid["log_count"] = np.log10(grid["n_jobs"])

heat = (
    alt.Chart(grid)
    .mark_rect()
    .encode(
        x=alt.X("log_nodes_lo:Q", title="log1p(NODES_REQUESTED)"),
        x2="log_nodes_hi:Q",
        y=alt.Y("log_runtime_lo:Q", title="log1p(RUNTIME_SECONDS)"),
        y2="log_runtime_hi:Q",
        color=alt.Color(
            "log_count:Q",
            title="log10(# jobs)",
            scale=alt.Scale(scheme="viridis"),
        ),
        tooltip=[
            alt.Tooltip("log_nodes_lo:Q", title="log1p nodes (lo)", format=".2f"),
            alt.Tooltip("log_runtime_lo:Q", title="log1p runtime (lo)", format=".2f"),
            alt.Tooltip("n_jobs:Q", title="# jobs"),
        ],
    )
)

# ---- Monotone trend: median log runtime within deciles of log nodes ----
d["node_decile"] = pd.qcut(d["log_nodes"], 10, duplicates="drop")
trend = (
    d.groupby("node_decile", observed=True)
    .agg(
        log_nodes_mid=("log_nodes", "median"),
        median_log_runtime=("log_runtime", "median"),
        n_jobs=("log_runtime", "size"),
    )
    .reset_index(drop=True)
)

trend_line = (
    alt.Chart(trend)
    .mark_line(color="red", strokeWidth=2.5)
    .encode(
        x="log_nodes_mid:Q",
        y="median_log_runtime:Q",
    )
)

trend_pts = (
    alt.Chart(trend)
    .mark_point(color="red", filled=True, size=70)
    .encode(
        x="log_nodes_mid:Q",
        y="median_log_runtime:Q",
        tooltip=[
            alt.Tooltip("log_nodes_mid:Q", title="median log1p nodes", format=".2f"),
            alt.Tooltip(
                "median_log_runtime:Q", title="median log1p runtime", format=".2f"
            ),
            alt.Tooltip("n_jobs:Q", title="# jobs in decile"),
        ],
    )
)

# ---- Annotation with the test result ----
p_txt = "< 1e-300" if (not np.isnan(p_value) and p_value < 1e-300) else f"{p_value:.3g}"
label = (
    f"Spearman rho = {rho:.3f}  (95% CI {rho_lo:.3f}, {rho_hi:.3f})   "
    f"p = {p_txt}   n = {n:,}   "
    + ("HYPOTHESIS SUPPORTED (rho > 0 and p < 0.01)" if significant
       else "HYPOTHESIS NOT SUPPORTED")
)
ann = pd.DataFrame({"label": [label]})

ann_text = (
    alt.Chart(ann)
    .mark_text(align="left", baseline="top", fontSize=12, color="black", dx=5, dy=5)
    .encode(text="label:N")
)

chart = (
    alt.layer(heat, trend_line, trend_pts)
    .properties(
        width=560,
        height=420,
        title="Do larger jobs run longer? Spearman test of log1p(NODES_REQUESTED) vs log1p(RUNTIME_SECONDS)",
    )
    & ann_text.properties(width=560, height=30)
)
