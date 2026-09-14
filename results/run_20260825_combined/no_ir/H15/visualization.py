
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint

alt.data_transformers.disable_max_rows()

# ---- Build analysis frame -------------------------------------------------
d = df[["WALLTIME_SECONDS", "RUNTIME_SECONDS"]].copy()
d = d[(d["WALLTIME_SECONDS"] > 0) & d["RUNTIME_SECONDS"].notna()]
d["frac"] = d["RUNTIME_SECONDS"] / d["WALLTIME_SECONDS"]
d = d[np.isfinite(d["frac"])]
d["frac_clipped"] = d["frac"].clip(upper=1.5)
d["Group"] = np.where(d["WALLTIME_SECONDS"] >= 5400,
                      "Walltime >= 5400s", "Walltime < 5400s")

# ---- Median + bootstrap CI of the median for each group -------------------
rng = np.random.default_rng(0)
rows = []
for g, sub in d.groupby("Group"):
    x = sub["frac"].to_numpy()
    n = len(x)
    med = float(np.median(x))
    # bootstrap CI for the median
    B = 1000
    boot_size = min(n, 20000)
    boots = np.median(rng.choice(x, size=(B, boot_size), replace=True), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # sign-test style: proportion of jobs with frac < 0.50 and its CI
    k = int((x < 0.50).sum())
    p_lo, p_hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    rows.append({"Group": g, "n": n, "median_frac": med,
                 "ci_low": float(lo), "ci_high": float(hi),
                 "pct_below_half": 100.0 * k / n,
                 "pct_ci_low": 100.0 * p_lo, "pct_ci_high": 100.0 * p_hi})

stats = pd.DataFrame(rows)
stats["label"] = (stats["median_frac"].round(3).astype(str)
                  + "  (95% CI " + stats["ci_low"].round(3).astype(str)
                  + "–" + stats["ci_high"].round(3).astype(str) + ");  "
                  + stats["pct_below_half"].round(1).astype(str) + "% below 0.50;  n="
                  + stats["n"].astype(str))

# ---- Histogram of runtime fraction per group (density, shared data) -------
bins = np.arange(0, 1.55, 0.05)
d["bin_start"] = pd.cut(d["frac_clipped"], bins=bins, right=False,
                        labels=bins[:-1]).astype(float)
hist = (d.dropna(subset=["bin_start"])
          .groupby(["Group", "bin_start"]).size().reset_index(name="count"))
hist["bin_end"] = hist["bin_start"] + 0.05
totals = hist.groupby("Group")["count"].transform("sum")
hist["share_pct"] = 100 * hist["count"] / totals
hist = hist.merge(stats[["Group", "median_frac", "ci_low", "ci_high", "label"]],
                  on="Group", how="left")

base = alt.Chart(hist)

bars = base.mark_bar(opacity=0.8).encode(
    x=alt.X("bin_start:Q", title="Runtime fraction = RUNTIME_SECONDS / WALLTIME_SECONDS (clipped at 1.5)",
            scale=alt.Scale(domain=[0, 1.5])),
    x2="bin_end:Q",
    y=alt.Y("share_pct:Q", title="Share of jobs in group (%)"),
    color=alt.Color("Group:N", legend=None),
    tooltip=["Group:N", "bin_start:Q", "bin_end:Q", "count:Q",
             alt.Tooltip("share_pct:Q", format=".2f")]
)

threshold = base.mark_rule(color="black", strokeDash=[6, 4], size=2).encode(
    x=alt.datum(0.5)
)

median_rule = base.mark_rule(color="firebrick", size=3).encode(
    x=alt.X("median_frac:Q"),
    tooltip=[alt.Tooltip("median_frac:Q", format=".3f", title="Median fraction"),
             alt.Tooltip("ci_low:Q", format=".3f", title="CI low"),
             alt.Tooltip("ci_high:Q", format=".3f", title="CI high")]
)

ci_band = base.mark_rect(color="firebrick", opacity=0.25).encode(
    x=alt.X("ci_low:Q"), x2=alt.X2("ci_high:Q")
)

labels = base.mark_text(align="left", dx=5, dy=-5, fontSize=11, color="black").encode(
    x=alt.datum(0.55),
    y=alt.value(12),
    text=alt.Text("label:N")
)

chart = alt.layer(bars, ci_band, median_rule, threshold, labels).facet(
    row=alt.Row("Group:N", title=None,
                sort=["Walltime >= 5400s", "Walltime < 5400s"]),
    data=hist
).resolve_scale(y="independent").properties(
    title="Median runtime fraction vs. the 0.50 threshold, by requested walltime (black dashed = 0.50, red = median with bootstrap 95% CI)"
)
