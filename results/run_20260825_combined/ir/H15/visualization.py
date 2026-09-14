
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Build the subject: fraction of requested walltime actually used ----
d = df[["RUNTIME_SECONDS", "WALLTIME_SECONDS"]].copy()
d = d[(d["WALLTIME_SECONDS"] > 0)]
d["frac"] = d["RUNTIME_SECONDS"] / d["WALLTIME_SECONDS"]

# ---- Apply the WHERE predicate: WALLTIME_SECONDS >= 5400 ----
sub = d[d["WALLTIME_SECONDS"] >= 5400].copy()
sub = sub[np.isfinite(sub["frac"])]
# clip extreme overruns for display purposes (keep raw for median)
sub["frac_display"] = sub["frac"].clip(upper=1.5)

median_frac = float(np.median(sub["frac"]))
n_jobs = int(len(sub))

# ---- Bootstrap 95% CI for the median ----
rng = np.random.default_rng(0)
vals = sub["frac"].to_numpy()
n_boot = 1000
boot_medians = np.empty(n_boot)
for i in range(n_boot):
    boot_medians[i] = np.median(rng.choice(vals, size=vals.size, replace=False) if False
                                else vals[rng.integers(0, vals.size, vals.size)])
ci_low, ci_high = np.percentile(boot_medians, [2.5, 97.5])

supported = ci_high < 0.50
verdict = "SUPPORTED" if supported else ("NOT SUPPORTED" if median_frac >= 0.50 else "AMBIGUOUS (CI overlaps 0.50)")

summary = pd.DataFrame({
    "median_frac": [median_frac],
    "ci_low": [ci_low],
    "ci_high": [ci_high],
    "threshold": [0.50],
    "n_jobs": [n_jobs],
    "label": [f"median = {median_frac:.3f}  (95% CI {ci_low:.3f}-{ci_high:.3f}), n = {n_jobs:,}  ->  {verdict}"]
})

base_w = 700

hist = alt.Chart(sub).mark_bar(color="#4c78a8", opacity=0.8).encode(
    x=alt.X("frac_display:Q",
            bin=alt.Bin(maxbins=60),
            title="Used fraction of requested walltime  (RUNTIME_SECONDS / WALLTIME_SECONDS)"),
    y=alt.Y("count():Q", title="Number of jobs"),
    tooltip=[alt.Tooltip("count():Q", title="jobs"),
             alt.Tooltip("frac_display:Q", bin=alt.Bin(maxbins=60), title="fraction bin")]
)

threshold_rule = alt.Chart(summary).mark_rule(color="firebrick", strokeDash=[6, 4], size=2).encode(
    x=alt.X("threshold:Q"),
    tooltip=[alt.Tooltip("threshold:Q", title="hypothesized bound (0.50)")]
)

median_rule = alt.Chart(summary).mark_rule(color="black", size=3).encode(
    x=alt.X("median_frac:Q"),
    tooltip=[alt.Tooltip("median_frac:Q", title="observed median", format=".3f"),
             alt.Tooltip("ci_low:Q", title="CI low", format=".3f"),
             alt.Tooltip("ci_high:Q", title="CI high", format=".3f")]
)

ci_band = alt.Chart(summary).mark_rect(color="black", opacity=0.25).encode(
    x=alt.X("ci_low:Q"),
    x2=alt.X2("ci_high:Q")
)

threshold_text = alt.Chart(summary).mark_text(
    align="left", dx=5, dy=-8, color="firebrick", fontSize=11
).encode(
    x=alt.X("threshold:Q"),
    y=alt.value(10),
    text=alt.value("hypothesized bound 0.50")
)

median_text = alt.Chart(summary).mark_text(
    align="right", dx=-5, dy=-8, color="black", fontSize=11
).encode(
    x=alt.X("median_frac:Q"),
    y=alt.value(10),
    text=alt.Text("median_frac:Q", format=".3f")
)

verdict_text = alt.Chart(summary).mark_text(
    align="left", dx=0, dy=0, fontSize=12, fontWeight="bold",
    color="darkgreen" if supported else "firebrick"
).encode(
    x=alt.value(5),
    y=alt.value(-10),
    text=alt.Text("label:N")
)

chart = alt.layer(
    hist, ci_band, threshold_rule, median_rule, threshold_text, median_text, verdict_text
).properties(
    width=base_w,
    height=380,
    title=alt.TitleParams(
        text="Median walltime utilization of long-walltime jobs (WALLTIME_SECONDS >= 5400)",
        subtitle="Hypothesis: MEDIAN(RUNTIME_SECONDS / WALLTIME_SECONDS) < 0.50  |  x-axis clipped at 1.5 for display; median/CI use unclipped values"
    )
).resolve_scale(x="shared")
