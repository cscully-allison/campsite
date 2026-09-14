
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# Build weekly units: COUNT(jobs) BY EACH(WEEK(QUEUED_TIMESTAMP))
# ---------------------------------------------------------------
d = df[["QUEUED_TIMESTAMP", "EXIT_CODE"]].copy()
d["QUEUED_TIMESTAMP"] = pd.to_datetime(d["QUEUED_TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["QUEUED_TIMESTAMP"])
d["week"] = d["QUEUED_TIMESTAMP"].dt.to_period("W").dt.start_time
d["failed"] = (d["EXIT_CODE"] != 0).astype(int)

weekly = (
    d.groupby("week")
     .agg(n_jobs=("failed", "size"), n_failed=("failed", "sum"))
     .reset_index()
)
weekly["fail_rate"] = weekly["n_failed"] / weekly["n_jobs"]

# @p.busy := weekly job count > 75th percentile of weekly job counts
thresh = weekly["n_jobs"].quantile(0.75)
weekly["Load regime"] = np.where(weekly["n_jobs"] > thresh, "Busy (top quartile)", "Not busy")

# ---------------------------------------------------------------
# Group-level failure rates + difference test (pooled job-level)
# ---------------------------------------------------------------
busy_weeks = weekly[weekly["Load regime"] == "Busy (top quartile)"]
calm_weeks = weekly[weekly["Load regime"] == "Not busy"]

# Two-sample t-test on weekly fail rates (statsmodels)
tstat, pval, _ = sm.stats.ttest_ind(
    busy_weeks["fail_rate"].values, calm_weeks["fail_rate"].values, usevar="unequal"
)
diff = busy_weeks["fail_rate"].mean() - calm_weeks["fail_rate"].mean()

# CI for each group mean weekly fail rate
summ_rows = []
for label, grp in [("Busy (top quartile)", busy_weeks), ("Not busy", calm_weeks)]:
    ds = sm.stats.DescrStatsW(grp["fail_rate"].values)
    lo, hi = ds.tconfint_mean()
    summ_rows.append({
        "Load regime": label,
        "mean_fail_rate": ds.mean,
        "ci_low": lo,
        "ci_high": hi,
        "n_weeks": len(grp),
    })
summary = pd.DataFrame(summ_rows)

label_txt = (
    "Diff (busy - not busy) = {:+.4f}   |   Welch t = {:.2f}, p = {:.4f}   |   "
    "weekly-count 75th pct = {:.0f} jobs"
).format(diff, tstat, pval, thresh)
summary["annotation"] = label_txt

# ---------------------------------------------------------------
# Visualization: weekly points (count vs fail rate, colored by regime)
# with group means + CIs overlaid
# ---------------------------------------------------------------
color_scale = alt.Scale(
    domain=["Not busy", "Busy (top quartile)"], range=["#4C78A8", "#E45756"]
)

points = alt.Chart(weekly).mark_point(size=70, filled=True, opacity=0.75).encode(
    x=alt.X("n_jobs:Q", title="Jobs queued in week (weekly volume)"),
    y=alt.Y("fail_rate:Q", title="Weekly failure rate (EXIT_CODE != 0)",
            axis=alt.Axis(format="%")),
    color=alt.Color("Load regime:N", scale=color_scale, title="Load regime"),
    tooltip=[
        alt.Tooltip("week:T", title="Week"),
        alt.Tooltip("n_jobs:Q", title="Jobs"),
        alt.Tooltip("n_failed:Q", title="Failed jobs"),
        alt.Tooltip("fail_rate:Q", title="Fail rate", format=".3f"),
        alt.Tooltip("Load regime:N"),
    ],
)

busy_cut = alt.Chart(pd.DataFrame({"x": [thresh]})).mark_rule(
    strokeDash=[6, 4], color="black"
).encode(x="x:Q")

mean_rules = alt.Chart(summary).mark_rule(size=3).encode(
    y=alt.Y("mean_fail_rate:Q"),
    color=alt.Color("Load regime:N", scale=color_scale),
    tooltip=[
        alt.Tooltip("Load regime:N"),
        alt.Tooltip("mean_fail_rate:Q", title="Mean weekly fail rate", format=".4f"),
        alt.Tooltip("ci_low:Q", format=".4f"),
        alt.Tooltip("ci_high:Q", format=".4f"),
        alt.Tooltip("n_weeks:Q", title="# weeks"),
    ],
)

ci_bands = alt.Chart(summary).mark_rect(opacity=0.15).encode(
    y=alt.Y("ci_low:Q"),
    y2=alt.Y2("ci_high:Q"),
    color=alt.Color("Load regime:N", scale=color_scale),
)

annot = alt.Chart(summary.head(1)).mark_text(
    align="left", baseline="top", dx=5, dy=5, fontSize=11
).encode(
    x=alt.value(5),
    y=alt.value(5),
    text=alt.Text("annotation:N"),
)

chart = (ci_bands + mean_rules + points + busy_cut + annot).properties(
    width=620,
    height=380,
    title="Do busy weeks (top-quartile job volume) have higher job failure rates?",
).resolve_scale(color="shared")
