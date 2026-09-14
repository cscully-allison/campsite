
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.nonparametric import rank_compare_2indep

alt.data_transformers.disable_max_rows()

# ---- Prepare data -------------------------------------------------------
d = df[["state_simple", "cpu_eff", "queue_wait"]].copy()
d["cpu_eff"] = pd.to_numeric(d["cpu_eff"], errors="coerce")
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d["state_simple"] = d["state_simple"].astype(str)

d = d[(d["state_simple"] == "COMPLETED")].dropna(subset=["cpu_eff", "queue_wait"])

LOW_T = 0.030006
HIGH_T = 0.922936

low = d.loc[d["cpu_eff"] <= LOW_T, "queue_wait"].to_numpy(dtype=float)
high = d.loc[d["cpu_eff"] >= HIGH_T, "queue_wait"].to_numpy(dtype=float)

# ---- Mann-Whitney U style rank test via statsmodels ---------------------
res = rank_compare_2indep(low, high, use_t=False)
p_value = float(res.pvalue)
stat = float(res.statistic)
# Probability a random "low" job waits longer than a random "high" job
p_superior = float(res.prob1)   # P(x_low < x_high) + 0.5 P(ties)
prob_low_gt_high = 1.0 - p_superior

n_low, n_high = len(low), len(high)
u_stat = prob_low_gt_high * n_low * n_high  # Mann-Whitney U (low vs high)

med_low = float(np.median(low))
med_high = float(np.median(high))
reject = p_value < 0.01

# ---- Empirical CDFs (thinned for plotting) ------------------------------
def ecdf_frame(x, label, n_points=400):
    xs = np.sort(x)
    cdf = np.arange(1, len(xs) + 1) / len(xs)
    if len(xs) > n_points:
        idx = np.unique(np.linspace(0, len(xs) - 1, n_points).astype(int))
        xs, cdf = xs[idx], cdf[idx]
    return pd.DataFrame({"queue_wait_sec": xs, "ecdf": cdf, "group": label})

lab_low = f"cpu_eff <= {LOW_T} (n={n_low:,})"
lab_high = f"cpu_eff >= {HIGH_T} (n={n_high:,})"

plot_df = pd.concat([ecdf_frame(low, lab_low), ecdf_frame(high, lab_high)], ignore_index=True)
plot_df["queue_wait_sec"] = plot_df["queue_wait_sec"].clip(lower=1.0)  # for log scale

med_df = pd.DataFrame({
    "queue_wait_sec": [max(med_low, 1.0), max(med_high, 1.0)],
    "group": [lab_low, lab_high],
})

base = alt.Chart(plot_df)

lines = base.mark_line(interpolate="step-after").encode(
    x=alt.X("queue_wait_sec:Q",
            scale=alt.Scale(type="log"),
            title="Queue wait (seconds, log scale)"),
    y=alt.Y("ecdf:Q", title="Empirical CDF", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("group:N", title="CPU efficiency group",
                    legend=alt.Legend(orient="bottom-right")),
    tooltip=[alt.Tooltip("group:N"),
             alt.Tooltip("queue_wait_sec:Q", format=",.0f"),
             alt.Tooltip("ecdf:Q", format=".3f")],
)

med_rules = alt.Chart(med_df).mark_rule(strokeDash=[5, 4], size=2).encode(
    x="queue_wait_sec:Q",
    color=alt.Color("group:N", legend=None),
    tooltip=[alt.Tooltip("group:N"), alt.Tooltip("queue_wait_sec:Q", title="median wait (s)", format=",.0f")],
)

annot_text = (
    f"Mann-Whitney (rank) test: U = {u_stat:,.0f}   z = {stat:.2f}   "
    f"p = {p_value:.3g}   ->   {'REJECT' if reject else 'FAIL TO REJECT'} H0 at alpha = 0.01"
    f"    |    P(wait_low > wait_high) = {prob_low_gt_high:.3f}"
    f"    |    medians: {med_low:,.0f}s vs {med_high:,.0f}s"
)
annot = alt.Chart(pd.DataFrame({"t": [annot_text]})).mark_text(
    align="left", baseline="top", fontSize=11, dx=5, dy=5, color="black"
).encode(text="t:N")

chart = alt.vconcat(
    (lines + med_rules).properties(
        width=620, height=340,
        title="Queue wait distributions for COMPLETED jobs: lowest vs highest CPU-efficiency quartile"
    ),
    annot.properties(width=620, height=30),
).resolve_scale(color="independent")
