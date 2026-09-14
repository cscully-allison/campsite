
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint

alt.data_transformers.disable_max_rows()

d = df.copy()
d["QUEUED_TS"] = pd.to_datetime(d["QUEUED_TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["QUEUED_TS"])
d["WEEK"] = d["QUEUED_TS"].dt.to_period("W").dt.start_time
d["FAIL"] = (d["EXIT_CODE"] != 0).astype(int)

wk = d.groupby("WEEK").agg(n_jobs=("FAIL", "size"), n_fail=("FAIL", "sum")).reset_index()
wk["fail_rate"] = wk["n_fail"] / wk["n_jobs"]
thr = wk["n_jobs"].quantile(0.75)
wk["Week Type"] = np.where(wk["n_jobs"] > thr, "High-volume weeks (>75th pct)", "Other weeks")

# Job-level group comparison (pooled rates + Wald CI + logistic regression test)
d = d.merge(wk[["WEEK", "Week Type"]], on="WEEK", how="left")
grp = d.groupby("Week Type").agg(n=("FAIL", "size"), k=("FAIL", "sum")).reset_index()
grp["rate"] = grp["k"] / grp["n"]
lo, hi = proportion_confint(grp["k"], grp["n"], alpha=0.05, method="wilson")
grp["lo"] = lo
grp["hi"] = hi

X = sm.add_constant((d["Week Type"] == "High-volume weeks (>75th pct)").astype(float).rename("high"))
res = sm.Logit(d["FAIL"], X).fit(disp=0)
pval = res.pvalues["high"]
coef = res.params["high"]
label = "Logistic regression: high-volume vs other, OR = {:.3f}, p = {:.3g}".format(np.exp(coef), pval)

base = alt.Chart(wk)

points = base.mark_point(filled=True, opacity=0.7).encode(
    x=alt.X("n_jobs:Q", title="Jobs submitted in calendar week"),
    y=alt.Y("fail_rate:Q", title="Share of jobs with EXIT_CODE != 0", axis=alt.Axis(format="%")),
    color=alt.Color("Week Type:N", title="Week type",
                    scale=alt.Scale(domain=["Other weeks", "High-volume weeks (>75th pct)"],
                                    range=["#4c78a8", "#e45756"])),
    size=alt.Size("n_jobs:Q", title="Weekly job count", scale=alt.Scale(range=[30, 300])),
    tooltip=[alt.Tooltip("WEEK:T", title="Week start"),
             alt.Tooltip("n_jobs:Q", title="Jobs"),
             alt.Tooltip("fail_rate:Q", title="Failure rate", format=".3f")]
)

thresh_rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(
    strokeDash=[6, 4], color="black").encode(x="t:Q")

thresh_text = alt.Chart(pd.DataFrame({"t": [thr], "lab": ["75th pct of weekly job counts"]})).mark_text(
    align="left", dx=5, dy=-5, baseline="top", color="black").encode(
    x="t:Q", y=alt.value(5), text="lab:N")

group_rules = alt.Chart(grp).mark_rule(strokeWidth=3).encode(
    y=alt.Y("rate:Q"),
    color=alt.Color("Week Type:N"),
    tooltip=[alt.Tooltip("Week Type:N"), alt.Tooltip("rate:Q", title="Pooled failure rate", format=".4f"),
             alt.Tooltip("lo:Q", format=".4f"), alt.Tooltip("hi:Q", format=".4f")]
)

band = alt.Chart(grp).mark_rect(opacity=0.15).encode(
    y=alt.Y("lo:Q"), y2=alt.Y2("hi:Q"), color=alt.Color("Week Type:N")
)

test_text = alt.Chart(pd.DataFrame({"lab": [label]})).mark_text(
    align="left", dx=5, dy=5, baseline="top", fontSize=12, color="black"
).encode(x=alt.value(5), y=alt.value(5), text="lab:N")

chart = (band + group_rules + points + thresh_rule + thresh_text + test_text).properties(
    width=620, height=380,
    title="Weekly job volume vs. non-zero EXIT_CODE rate (horizontal lines = pooled rate per group, 95% Wilson CI band)"
).resolve_scale(color="shared")
