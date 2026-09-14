
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Extract the quantity of interest -------------------------------------
qw = pd.to_numeric(pd.Series(df["queue_wait"]), errors="coerce").astype("float64")
qw = qw.dropna()
qw = qw[np.isfinite(qw)]

max_qw = float(qw.max())
p75_qw = float(np.percentile(qw, 75))
ratio = max_qw / p75_qw if p75_qw > 0 else np.nan
threshold = 100.0

# ---- Bootstrap uncertainty on the ratio (numpy resampling) -----------------
rng = np.random.default_rng(0)
vals = qw.to_numpy()
n = vals.size
sample_n = int(min(n, 200_000))          # subsample size per bootstrap draw
n_boot = 200
boot_ratios = np.empty(n_boot, dtype="float64")
for b in range(n_boot):
    idx = rng.integers(0, n, sample_n)
    s = vals[idx]
    p75_b = np.percentile(s, 75)
    boot_ratios[b] = (s.max() / p75_b) if p75_b > 0 else np.nan
boot_ratios = boot_ratios[np.isfinite(boot_ratios)]
lo, hi = np.percentile(boot_ratios, [2.5, 97.5])

# ---- Panel 1: distribution of queue_wait (log scale) with P75 and MAX ------
plot_vals = qw[qw > 0]
if plot_vals.size > 300_000:
    plot_vals = pd.Series(rng.choice(plot_vals.to_numpy(), 300_000, replace=False))

log_v = np.log10(plot_vals.to_numpy())
counts, edges = np.histogram(log_v, bins=60)
hist_df = pd.DataFrame({
    "wait_low": 10 ** edges[:-1],
    "wait_high": 10 ** edges[1:],
    "n_jobs": counts,
})

hist = (
    alt.Chart(hist_df)
    .mark_bar(color="#4c78a8", opacity=0.85)
    .encode(
        x=alt.X("wait_low:Q", scale=alt.Scale(type="log"),
                title="queue_wait (seconds, log scale)"),
        x2="wait_high:Q",
        y=alt.Y("n_jobs:Q", title="Number of jobs"),
        tooltip=[alt.Tooltip("wait_low:Q", title="bin start (s)", format=".3s"),
                 alt.Tooltip("wait_high:Q", title="bin end (s)", format=".3s"),
                 alt.Tooltip("n_jobs:Q", title="jobs", format=",")],
    )
)

marker_df = pd.DataFrame({
    "statistic": ["PERCENTILE(queue_wait, 0.75)", "MAX(queue_wait)"],
    "value": [p75_qw, max_qw],
})
markers = (
    alt.Chart(marker_df)
    .mark_rule(size=2.5)
    .encode(
        x=alt.X("value:Q", scale=alt.Scale(type="log")),
        color=alt.Color("statistic:N", title="Statistic",
                        scale=alt.Scale(range=["#e45756", "#54a24b"])),
        tooltip=[alt.Tooltip("statistic:N"), alt.Tooltip("value:Q", format=",.0f")],
    )
)
marker_text = (
    alt.Chart(marker_df)
    .mark_text(align="left", dx=4, dy=-6, fontSize=11)
    .encode(
        x=alt.X("value:Q", scale=alt.Scale(type="log")),
        y=alt.value(8),
        text=alt.Text("value:Q", format=",.0f"),
        color=alt.Color("statistic:N", legend=None,
                        scale=alt.Scale(range=["#e45756", "#54a24b"])),
    )
)

panel1 = (hist + markers + marker_text).properties(
    width=620, height=250,
    title="Distribution of queue_wait with P75 and MAX marked"
)

# ---- Panel 2: observed ratio vs. threshold of 100 --------------------------
ratio_df = pd.DataFrame({
    "label": ["MAX / P75 ratio"],
    "ratio": [ratio],
    "ci_low": [lo],
    "ci_high": [hi],
    "max_queue_wait": [max_qw],
    "p75_queue_wait": [p75_qw],
    "supports_hypothesis": ["yes" if ratio > threshold else "no"],
})

ci_band = (
    alt.Chart(ratio_df)
    .mark_rule(size=6, opacity=0.35, color="#4c78a8")
    .encode(
        x=alt.X("ci_low:Q", scale=alt.Scale(type="log"),
                title="Ratio  MAX(queue_wait) / PERCENTILE(queue_wait, 0.75)  (log scale)"),
        x2="ci_high:Q",
        y=alt.Y("label:N", title=None),
    )
)
ratio_pt = (
    alt.Chart(ratio_df)
    .mark_point(size=180, filled=True)
    .encode(
        x=alt.X("ratio:Q", scale=alt.Scale(type="log")),
        y=alt.Y("label:N", title=None),
        color=alt.Color("supports_hypothesis:N", title="ratio > 100 ?",
                        scale=alt.Scale(domain=["yes", "no"],
                                        range=["#54a24b", "#e45756"])),
        tooltip=[alt.Tooltip("ratio:Q", title="observed ratio", format=".2f"),
                 alt.Tooltip("ci_low:Q", title="bootstrap 2.5%", format=".2f"),
                 alt.Tooltip("ci_high:Q", title="bootstrap 97.5%", format=".2f"),
                 alt.Tooltip("max_queue_wait:Q", title="MAX", format=",.0f"),
                 alt.Tooltip("p75_queue_wait:Q", title="P75", format=",.0f"),
                 alt.Tooltip("supports_hypothesis:N", title="supports")],
    )
)
thresh_df = pd.DataFrame({"threshold": [threshold]})
thresh_rule = (
    alt.Chart(thresh_df)
    .mark_rule(strokeDash=[6, 4], color="black", size=2)
    .encode(x=alt.X("threshold:Q", scale=alt.Scale(type="log")))
)
thresh_txt = (
    alt.Chart(thresh_df)
    .mark_text(text="threshold = 100", align="left", dx=5, dy=-40, fontSize=11)
    .encode(x=alt.X("threshold:Q", scale=alt.Scale(type="log")))
)
ratio_txt = (
    alt.Chart(ratio_df)
    .mark_text(align="left", dx=12, dy=-14, fontSize=12, fontWeight="bold")
    .encode(
        x=alt.X("ratio:Q", scale=alt.Scale(type="log")),
        y=alt.Y("label:N"),
        text=alt.Text("ratio:Q", format=".1f"),
    )
)

panel2 = (ci_band + ratio_pt + thresh_rule + thresh_txt + ratio_txt).properties(
    width=620, height=110,
    title="Hypothesis test: MAX(queue_wait) / P75(queue_wait) > 100 (bootstrap 95% band)"
)

chart = alt.vconcat(panel1, panel2).resolve_scale(color="independent").properties(
    title="Is the maximum queue wait more than 100x the 75th-percentile queue wait?"
)
