
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

alt.data_transformers.disable_max_rows()

HOT_THRESHOLD = 54.25

d = df[["HOST", "GPU_TEMPERATURE_AVG"]].copy()
d["is_hot"] = (d["GPU_TEMPERATURE_AVG"] >= HOT_THRESHOLD).astype(int)

# Per-host counts and hot shares
per_host = d.groupby("HOST").agg(
    host_count=("is_hot", "size"),
    hot_count=("is_hot", "sum"),
).reset_index()
per_host["hot_share"] = per_host["hot_count"] / per_host["host_count"]

# 90th percentile cut on host sample counts
top_cut = float(np.percentile(per_host["host_count"], 90))
per_host["Group"] = np.where(per_host["host_count"] >= top_cut,
                             "Top 10% busiest hosts", "Remaining hosts")

# Pooled group-level hot shares (matches the formal definition: rows pooled within group)
grp = per_host.groupby("Group").agg(
    hot_count=("hot_count", "sum"),
    n_rows=("host_count", "sum"),
    n_hosts=("HOST", "count"),
).reset_index()
grp["hot_share"] = grp["hot_count"] / grp["n_rows"]

lo, hi = proportion_confint(grp["hot_count"].values, grp["n_rows"].values,
                            alpha=0.05, method="wilson")
grp["ci_low"] = lo
grp["ci_high"] = hi

top_row = grp[grp["Group"] == "Top 10% busiest hosts"].iloc[0]
rest_row = grp[grp["Group"] == "Remaining hosts"].iloc[0]
diff = float(top_row["hot_share"] - rest_row["hot_share"])

zstat, pval = proportions_ztest(
    count=np.array([top_row["hot_count"], rest_row["hot_count"]], dtype=float),
    nobs=np.array([top_row["n_rows"], rest_row["n_rows"]], dtype=float),
)

grp["label"] = grp.apply(
    lambda r: f'{r["hot_share"]:.3f}  (n={int(r["n_rows"]):,} rows, {int(r["n_hosts"])} hosts)', axis=1
)

order = ["Top 10% busiest hosts", "Remaining hosts"]

bars = alt.Chart(grp).mark_bar(size=60).encode(
    x=alt.X("Group:N", sort=order, title=None),
    y=alt.Y("hot_share:Q", title=f"Share of samples with GPU_TEMPERATURE_AVG >= {HOT_THRESHOLD}",
            scale=alt.Scale(domain=[0, max(0.5, float(grp["hot_share"].max()) * 1.4)])),
    color=alt.Color("Group:N", sort=order, legend=None),
    tooltip=[alt.Tooltip("Group:N"), alt.Tooltip("hot_share:Q", format=".4f"),
             alt.Tooltip("ci_low:Q", format=".4f"), alt.Tooltip("ci_high:Q", format=".4f"),
             alt.Tooltip("n_rows:Q", format=","), alt.Tooltip("n_hosts:Q")]
).properties(width=340, height=340)

ci = alt.Chart(grp).mark_rule(strokeWidth=2, color="black").encode(
    x=alt.X("Group:N", sort=order),
    y="ci_low:Q",
    y2="ci_high:Q",
)

pts = alt.Chart(per_host).mark_point(filled=True, opacity=0.35, size=25, color="#333").encode(
    x=alt.X("Group:N", sort=order),
    xOffset=alt.XOffset("jitter:Q", scale=alt.Scale(domain=[-3, 3])),
    y=alt.Y("hot_share:Q"),
    tooltip=["HOST:N", alt.Tooltip("host_count:Q", format=","),
             alt.Tooltip("hot_share:Q", format=".3f")]
).transform_calculate(jitter="(random()-0.5)*2")

txt = alt.Chart(grp).mark_text(dy=-8, fontSize=11).encode(
    x=alt.X("Group:N", sort=order),
    y=alt.Y("ci_high:Q"),
    text=alt.Text("label:N"),
)

ann = pd.DataFrame([{
    "note": (f"count cutoff (P90) = {top_cut:,.0f} rows/host   |   "
             f"difference (top - rest) = {diff:+.4f}   |   two-proportion z-test p = {pval:.3g}   |   "
             f"hypothesis (diff > 0): {'SUPPORTED' if diff > 0 else 'NOT SUPPORTED'}")
}])
ann_chart = alt.Chart(ann).mark_text(align="left", fontSize=11, dx=-160, dy=0).encode(
    text="note:N"
).properties(width=340, height=30)

chart = alt.vconcat(
    (bars + ci + pts + txt).properties(
        title="Hot-sample share: top-decile-volume hosts vs. the rest"
    ),
    ann_chart
).resolve_scale(x="independent")
