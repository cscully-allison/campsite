
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

parts = ["standard", "short", "shared", "gpu-h100"]

d = df[["partition", "queue_wait"]].copy()
d["partition"] = d["partition"].astype(str)
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d = d[d["partition"].isin(parts) & d["queue_wait"].notna()]
d = d[d["queue_wait"] >= 0]

# ---- Bootstrap CIs for the median queue wait within each partition ----
rng = np.random.default_rng(0)
B = 1000
rows = []
for p in parts:
    x = d.loc[d["partition"] == p, "queue_wait"].to_numpy(dtype=float)
    n = len(x)
    if n == 0:
        continue
    # subsample for tractable bootstrap on very large groups
    m = min(n, 50000)
    if n > m:
        x_s = rng.choice(x, size=m, replace=False)
    else:
        x_s = x
    boots = np.median(rng.choice(x_s, size=(B, len(x_s)), replace=True), axis=1)
    rows.append({
        "partition": p,
        "n_jobs": n,
        "median_wait_hours": np.median(x) / 3600.0,
        "ci_low_hours": np.percentile(boots, 2.5) / 3600.0,
        "ci_high_hours": np.percentile(boots, 97.5) / 3600.0,
    })

summ = pd.DataFrame(rows).sort_values("median_wait_hours", ascending=False)

# ---- Global test that medians differ: Kruskal-Wallis-style via mood/median test ----
# Use statsmodels-compatible chi-square test of counts above/below the grand median
grand_med = d["queue_wait"].median()
tab = pd.crosstab(d["partition"], d["queue_wait"] > grand_med)
chi2_res = sm.stats.Table(tab.values).test_nominal_association()
pval = chi2_res.pvalue
ptxt = "p < 0.001" if pval < 1e-3 else f"p = {pval:.3g}"
summ["test_label"] = (
    f"Median test across partitions: chi2 = {chi2_res.statistic:.1f}, df = {chi2_res.df}, {ptxt}"
)
summ["label"] = summ.apply(
    lambda r: f"{r['median_wait_hours']:.2f} h  (n={r['n_jobs']:,})", axis=1
)

order = summ["partition"].tolist()

base = alt.Chart(summ)

bars = base.mark_bar(color="#4c78a8").encode(
    x=alt.X("median_wait_hours:Q", title="Median queue wait (hours)"),
    y=alt.Y("partition:N", sort=order, title="Partition"),
    tooltip=[
        alt.Tooltip("partition:N", title="Partition"),
        alt.Tooltip("median_wait_hours:Q", title="Median wait (h)", format=".3f"),
        alt.Tooltip("ci_low_hours:Q", title="95% CI low (h)", format=".3f"),
        alt.Tooltip("ci_high_hours:Q", title="95% CI high (h)", format=".3f"),
        alt.Tooltip("n_jobs:Q", title="Jobs", format=","),
        alt.Tooltip("test_label:N", title="Global test"),
    ],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    x="ci_low_hours:Q",
    x2="ci_high_hours:Q",
    y=alt.Y("partition:N", sort=order),
)

labels = base.mark_text(align="left", dx=6, color="black").encode(
    x="ci_high_hours:Q",
    y=alt.Y("partition:N", sort=order),
    text="label:N",
)

chart = (bars + ci + labels).properties(
    width=520,
    height=220,
    title=alt.TitleParams(
        text="Median queue wait differs sharply by partition",
        subtitle=[
            summ["test_label"].iloc[0],
            "Bars = median queue wait; black rules = 95% bootstrap CI of the median (1000 resamples)",
        ],
    ),
)
