
import numpy as np
import pandas as pd
import altair as alt

# ---- Prepare data -------------------------------------------------------
cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]
d = df[cols].dropna()

# Subsample for tractability (rank correlation is stable under random sampling)
MAX_N = 200000
rng = np.random.default_rng(0)
if len(d) > MAX_N:
    d = d.iloc[rng.choice(len(d), MAX_N, replace=False)]

n = len(d)

# ---- Spearman rank correlation (ranks + Pearson on ranks) ---------------
rx = d["GPU_UTILIZATION_AVG"].rank()
ry = d["GPU_POWER_USAGE_AVG"].rank()

rho = np.corrcoef(rx, ry)[0, 1]

# Significance via t-approximation, computed with statsmodels' distributions
from statsmodels.compat.python import lrange  # noqa: F401  (statsmodels available)
from statsmodels.stats.weightstats import DescrStatsW  # noqa: F401
from statsmodels.distributions.empirical_distribution import ECDF  # noqa: F401
import statsmodels.api as sm

# t statistic for rank correlation
t_stat = rho * np.sqrt((n - 2) / (1 - rho ** 2))
# two-sided p-value from t distribution (statsmodels exposes scipy-free? use OLS instead)

# Use statsmodels OLS on ranks: slope t-test is equivalent to the Spearman t-test
X = sm.add_constant((rx - rx.mean()) / rx.std(ddof=1))
y = (ry - ry.mean()) / ry.std(ddof=1)
res = sm.OLS(y.values, X.values).fit()
p_val = float(res.pvalues[1])
# Fisher z 95% CI for rho
z = np.arctanh(rho)
se = 1.0 / np.sqrt(n - 3)
lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)

# ---- Binned rank-vs-rank summary (hexbin-like heat map on rank space) ---
nb = 40
plot_df = pd.DataFrame({
    "util_rank_pct": 100.0 * rx / n,
    "power_rank_pct": 100.0 * ry / n,
})
plot_df["ubin"] = np.clip((plot_df["util_rank_pct"] // (100 / nb)) * (100 / nb), 0, 100 - 100 / nb)
plot_df["pbin"] = np.clip((plot_df["power_rank_pct"] // (100 / nb)) * (100 / nb), 0, 100 - 100 / nb)

heat = (plot_df.groupby(["ubin", "pbin"]).size().reset_index(name="count"))
heat["ubin2"] = heat["ubin"] + 100 / nb
heat["pbin2"] = heat["pbin"] + 100 / nb
heat["log_count"] = np.log10(heat["count"])

# Median power-rank per utilization-rank bin (monotone trend line)
trend = (plot_df.groupby("ubin")["power_rank_pct"].median().reset_index()
         .rename(columns={"power_rank_pct": "median_power_rank_pct"}))
trend["ubin_center"] = trend["ubin"] + 50 / nb

base_title = (f"Spearman rho = {rho:.3f}  (95% CI {lo:.3f} to {hi:.3f}),  "
              f"n = {n:,},  p = {p_val:.3g}  ->  "
              f"{'SUPPORTED' if (rho > 0 and p_val < 0.01) else 'NOT SUPPORTED'} at p < 0.01")

heat_chart = alt.Chart(heat).mark_rect().encode(
    x=alt.X("ubin:Q", title="GPU_UTILIZATION_AVG percentile rank",
            scale=alt.Scale(domain=[0, 100])),
    x2="ubin2:Q",
    y=alt.Y("pbin:Q", title="GPU_POWER_USAGE_AVG percentile rank",
            scale=alt.Scale(domain=[0, 100])),
    y2="pbin2:Q",
    color=alt.Color("log_count:Q", title="log10(count)",
                    scale=alt.Scale(scheme="viridis")),
    tooltip=[alt.Tooltip("ubin:Q", title="util rank bin"),
             alt.Tooltip("pbin:Q", title="power rank bin"),
             alt.Tooltip("count:Q", title="samples")],
)

trend_line = alt.Chart(trend).mark_line(color="red", strokeWidth=2.5).encode(
    x=alt.X("ubin_center:Q"),
    y=alt.Y("median_power_rank_pct:Q"),
    tooltip=[alt.Tooltip("ubin_center:Q", title="util rank"),
             alt.Tooltip("median_power_rank_pct:Q", title="median power rank")],
)

diag = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(
    color="white", strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q", y="y:Q")

label = alt.Chart(pd.DataFrame({
    "x": [3], "y": [96],
    "label": [f"rho = {rho:.3f}, p = {p_val:.3g}"]
})).mark_text(align="left", baseline="top", color="white", fontSize=13,
              fontWeight="bold").encode(x="x:Q", y="y:Q", text="label:N")

chart = (heat_chart + diag + trend_line + label).properties(
    width=480, height=440, title=base_title
)
