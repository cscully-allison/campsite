
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

REF = 38.5
HOST_ID = "x3001c0s1b0n0"

# --- Subset the host of interest -------------------------------------------
vals = df.loc[df["HOST"] == HOST_ID, "GPU_TEMPERATURE_AVG"].dropna().to_numpy()
n = vals.size
obs_median = float(np.median(vals))

# --- Sign test (exact binomial) for H0: median == 38.5 ----------------------
from statsmodels.stats.descriptivestats import sign_test
stat, pval = sign_test(vals, mu0=REF)

# --- Bootstrap CI for the median --------------------------------------------
rng = np.random.default_rng(0)
B = 2000
boot = np.median(rng.choice(vals, size=(B, min(n, 20000)), replace=True), axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5])

summary = pd.DataFrame({
    "label": [f"{HOST_ID} median"],
    "median": [obs_median],
    "lo": [float(lo)],
    "hi": [float(hi)],
    "n": [n],
    "p_value": [float(pval)],
    "diff": [obs_median - REF],
})
summary["annotation"] = (
    "median = " + summary["median"].round(2).astype(str)
    + "  (95% CI " + summary["lo"].round(2).astype(str) + "–" + summary["hi"].round(2).astype(str) + ")"
    + " | diff vs 38.5 = " + summary["diff"].round(2).astype(str)
    + " | sign-test p = " + summary["p_value"].map(lambda v: f"{v:.3g}")
    + " | n = " + summary["n"].astype(str)
)

# --- Distribution histogram --------------------------------------------------
bins = np.histogram_bin_edges(vals, bins=60)
counts, edges = np.histogram(vals, bins=bins)
hist = pd.DataFrame({
    "temp_lo": edges[:-1],
    "temp_hi": edges[1:],
    "count": counts,
})
hist["pct"] = 100 * hist["count"] / hist["count"].sum()

base_w, base_h = 620, 300

hist_layer = alt.Chart(hist).mark_bar(color="#9ecae1").encode(
    x=alt.X("temp_lo:Q", title="GPU_TEMPERATURE_AVG (°C)",
            scale=alt.Scale(domain=[float(edges[0]), float(edges[-1])])),
    x2="temp_hi:Q",
    y=alt.Y("pct:Q", title="% of samples for host"),
    tooltip=[alt.Tooltip("temp_lo:Q", title="bin start", format=".2f"),
             alt.Tooltip("temp_hi:Q", title="bin end", format=".2f"),
             alt.Tooltip("count:Q", title="samples"),
             alt.Tooltip("pct:Q", title="% of samples", format=".2f")],
)

ref_rule = alt.Chart(pd.DataFrame({"x": [REF]})).mark_rule(
    color="black", strokeDash=[6, 4], size=2
).encode(x="x:Q", tooltip=alt.Tooltip("x:Q", title="fleet reference median"))

ref_text = alt.Chart(pd.DataFrame({"x": [REF], "t": ["fleet median 38.5°C"]})).mark_text(
    align="right", dx=-6, dy=-8, baseline="top", color="black", fontSize=11
).encode(x="x:Q", y=alt.value(0), text="t:N")

med_rule = alt.Chart(summary).mark_rule(color="#d62728", size=3).encode(
    x="median:Q",
    tooltip=[alt.Tooltip("median:Q", format=".2f"),
             alt.Tooltip("lo:Q", title="CI low", format=".2f"),
             alt.Tooltip("hi:Q", title="CI high", format=".2f"),
             alt.Tooltip("p_value:Q", title="sign-test p", format=".3g")],
)

ci_band = alt.Chart(summary).mark_rect(color="#d62728", opacity=0.25).encode(
    x="lo:Q", x2="hi:Q"
)

med_text = alt.Chart(summary).mark_text(
    align="left", dx=6, dy=10, color="#d62728", fontSize=11
).encode(x="median:Q", y=alt.value(0), text=alt.Text("median:Q", format=".2f"))

annot = alt.Chart(summary).mark_text(
    align="left", fontSize=12, color="#333"
).encode(
    x=alt.value(5), y=alt.value(base_h + 18), text="annotation:N"
)

chart = alt.layer(
    hist_layer, ci_band, ref_rule, med_rule, ref_text, med_text, annot
).properties(
    width=base_w, height=base_h,
    title=f"Is the median GPU_TEMPERATURE_AVG of {HOST_ID} above the fleet reference of 38.5°C?"
).resolve_scale(x="shared")
