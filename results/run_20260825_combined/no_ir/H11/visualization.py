
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

# --- Define groups: top decile of hosts by observation count ---
host_counts = df.groupby("HOST").size().rename("n_obs")
cut = host_counts.quantile(0.90)
top_hosts = set(host_counts[host_counts >= cut].index)

work = pd.DataFrame({
    "HOST": df["HOST"].values,
    "hot": (df["GPU_TEMPERATURE_AVG"].values >= 54.25).astype(int),
})
work["Group"] = np.where(work["HOST"].isin(top_hosts),
                         "Top decile hosts", "All other hosts")

agg = work.groupby("Group")["hot"].agg(hot_count="sum", n="count").reset_index()
agg["proportion"] = agg["hot_count"] / agg["n"]

# Wilson 95% CIs per group
lo, hi = proportion_confint(agg["hot_count"], agg["n"], alpha=0.05, method="wilson")
agg["ci_low"] = lo
agg["ci_high"] = hi
agg["n_hosts"] = agg["Group"].map({
    "Top decile hosts": len(top_hosts),
    "All other hosts": len(host_counts) - len(top_hosts),
})

# Two-proportion z-test (top decile vs others)
top = agg.loc[agg["Group"] == "Top decile hosts"].iloc[0]
oth = agg.loc[agg["Group"] == "All other hosts"].iloc[0]
zstat, pval = proportions_ztest(
    count=np.array([top["hot_count"], oth["hot_count"]]),
    nobs=np.array([top["n"], oth["n"]]),
    alternative="larger",
)
diff = top["proportion"] - oth["proportion"]
se_diff = np.sqrt(top["proportion"] * (1 - top["proportion"]) / top["n"]
                  + oth["proportion"] * (1 - oth["proportion"]) / oth["n"])
d_lo, d_hi = diff - 1.96 * se_diff, diff + 1.96 * se_diff

annotation = (
    f"Difference (top decile - others) = {diff*100:+.2f} pp "
    f"[95% CI {d_lo*100:+.2f}, {d_hi*100:+.2f}]   |   "
    f"z = {zstat:.2f}, one-sided p = {pval:.3g}   |   "
    f"host-count cutoff = {cut:.0f} obs"
)
agg["label"] = (agg["proportion"] * 100).round(2).astype(str) + "%"
agg["Annotation"] = annotation

base = alt.Chart(agg)

bars = base.mark_bar(size=70).encode(
    x=alt.X("Group:N", title=None, sort=["Top decile hosts", "All other hosts"]),
    y=alt.Y("proportion:Q", title="Proportion of hot readings (GPU_TEMPERATURE_AVG >= 54.25 C)",
            scale=alt.Scale(zero=True), axis=alt.Axis(format="%")),
    color=alt.Color("Group:N", legend=None),
    tooltip=[
        alt.Tooltip("Group:N"),
        alt.Tooltip("n_hosts:Q", title="Hosts"),
        alt.Tooltip("n:Q", title="Readings", format=","),
        alt.Tooltip("hot_count:Q", title="Hot readings", format=","),
        alt.Tooltip("proportion:Q", title="Proportion hot", format=".4f"),
        alt.Tooltip("ci_low:Q", title="CI low", format=".4f"),
        alt.Tooltip("ci_high:Q", title="CI high", format=".4f"),
    ],
)

err = base.mark_rule(strokeWidth=2, color="black").encode(
    x=alt.X("Group:N", sort=["Top decile hosts", "All other hosts"]),
    y="ci_low:Q",
    y2="ci_high:Q",
)

labels = base.mark_text(dy=-10, fontSize=12).encode(
    x=alt.X("Group:N", sort=["Top decile hosts", "All other hosts"]),
    y="ci_high:Q",
    text="label:N",
)

note = base.mark_text(align="left", baseline="top", fontSize=11, dx=-60, dy=10).encode(
    text="Annotation:N",
).transform_filter(alt.datum.Group == "All other hosts")

chart = (bars + err + labels).properties(
    width=340, height=340,
    title="Hot-reading rate: top-decile-observation hosts vs all other hosts (95% Wilson CIs)"
) & note.properties(width=340, height=30)
