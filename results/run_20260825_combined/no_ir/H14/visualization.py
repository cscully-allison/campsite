
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Prepare data ----
d = df.loc[df["NODES_REQUESTED"] > 0, ["NODES_REQUESTED", "RUNTIME_SECONDS"]].dropna().copy()
d["log_nodes"] = np.log1p(d["NODES_REQUESTED"])
d["log_runtime"] = np.log1p(d["RUNTIME_SECONDS"])

# ---- Spearman rank correlation (computed via ranks + Pearson formula) ----
rx = d["log_nodes"].rank()
ry = d["log_runtime"].rank()
n = len(d)
rho = np.corrcoef(rx, ry)[0, 1]

# t-approximation for the significance of Spearman's rho (large-sample)
t_stat = rho * np.sqrt((n - 2) / max(1e-12, (1 - rho**2)))

# Two-sided p-value from the normal approximation of the t distribution (n is huge)
# survival function of standard normal via erf-free complementary approach
from math import erfc, sqrt
p_value = erfc(abs(t_stat) / sqrt(2))  # two-sided normal approximation

# Fisher z-transform 99% CI for rho
z = np.arctanh(rho)
se = 1.0 / np.sqrt(n - 3)
z_crit = 2.5758293035489004  # 99% two-sided
ci_low, ci_high = np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)

# ---- Binned rank-rank surface for plotting ----
d["pct_nodes"] = 100.0 * (rx - 0.5) / n
d["pct_runtime"] = 100.0 * (ry - 0.5) / n

nb = 25
edges = np.linspace(0, 100, nb + 1)
centers = (edges[:-1] + edges[1:]) / 2
d["bx"] = pd.cut(d["pct_nodes"], bins=edges, labels=centers, include_lowest=True).astype(float)
d["by"] = pd.cut(d["pct_runtime"], bins=edges, labels=centers, include_lowest=True).astype(float)

heat = d.groupby(["bx", "by"], as_index=False).size().rename(columns={"size": "n_jobs"})
heat["pct_of_jobs"] = 100.0 * heat["n_jobs"] / n
heat = heat.rename(columns={"bx": "nodes_rank_pct", "by": "runtime_rank_pct"})

# Mean runtime-rank percentile within each node-rank bin (monotone trend line)
trend = d.groupby("bx", as_index=False)["pct_runtime"].mean().rename(
    columns={"bx": "nodes_rank_pct", "pct_runtime": "mean_runtime_rank_pct"}
)

bw = 100.0 / nb

base_heat = alt.Chart(heat).mark_rect().encode(
    x=alt.X("nodes_rank_pct:Q", bin=alt.Bin(step=bw, extent=[0, 100]),
            title="Rank percentile of log1p(NODES_REQUESTED)"),
    y=alt.Y("runtime_rank_pct:Q", bin=alt.Bin(step=bw, extent=[0, 100]),
            title="Rank percentile of log1p(RUNTIME_SECONDS)"),
    color=alt.Color("pct_of_jobs:Q", title="% of jobs",
                    scale=alt.Scale(scheme="viridis")),
    tooltip=[alt.Tooltip("nodes_rank_pct:Q", title="Node rank pct"),
             alt.Tooltip("runtime_rank_pct:Q", title="Runtime rank pct"),
             alt.Tooltip("n_jobs:Q", title="Jobs"),
             alt.Tooltip("pct_of_jobs:Q", title="% of jobs", format=".3f")]
)

trend_line = alt.Chart(trend).mark_line(color="red", size=3).encode(
    x=alt.X("nodes_rank_pct:Q"),
    y=alt.Y("mean_runtime_rank_pct:Q"),
    tooltip=[alt.Tooltip("nodes_rank_pct:Q", title="Node rank pct"),
             alt.Tooltip("mean_runtime_rank_pct:Q", title="Mean runtime rank pct", format=".1f")]
)

diag = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(
    color="white", strokeDash=[4, 4], size=1.5, opacity=0.7
).encode(x="x:Q", y="y:Q")

label = (
    f"Spearman rho = {rho:.3f}   99% CI [{ci_low:.3f}, {ci_high:.3f}]   "
    f"n = {n:,}   p {'< 1e-300' if p_value < 1e-300 else f'= {p_value:.3g}'}   "
    f"-> {'SUPPORTED' if (rho > 0 and p_value < 0.01) else 'NOT SUPPORTED'} (positive, p < 0.01)"
)
ann = alt.Chart(pd.DataFrame({"x": [2], "y": [97], "t": [label]})).mark_text(
    align="left", baseline="top", fontSize=12, fontWeight="bold", color="black"
).encode(x=alt.X("x:Q"), y=alt.Y("y:Q"), text="t:Q" if False else "t:N")

chart = (base_heat + diag + trend_line + ann).properties(
    width=520, height=520,
    title="Spearman rank association: nodes requested vs. runtime (NODES_REQUESTED > 0)"
)
