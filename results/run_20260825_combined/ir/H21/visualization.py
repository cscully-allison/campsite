
import numpy as np
import pandas as pd
import altair as alt

THRESHOLD = 221.9125
UTIL_CUTOFF = 98.5

# --- Filter: GPU_UTILIZATION_AVG >= 98.5 ---
sub = df.loc[df["GPU_UTILIZATION_AVG"] >= UTIL_CUTOFF, "GPU_POWER_USAGE_AVG"].dropna()
vals = sub.to_numpy(dtype=float)
n = vals.size

# --- Point estimate: median ---
med = float(np.median(vals))

# --- Bootstrap CI for the median (distribution-free uncertainty) ---
rng = np.random.default_rng(0)
n_boot = 1000
boot_sample_size = min(n, 200000)  # cap for tractability on very large data
boot_meds = np.empty(n_boot, dtype=float)
for i in range(n_boot):
    idx = rng.integers(0, n, boot_sample_size)
    boot_meds[i] = np.median(vals[idx])
ci_lo, ci_hi = np.percentile(boot_meds, [2.5, 97.5])

# --- Distribution of the filtered values (histogram) ---
lo, hi = float(np.min(vals)), float(np.max(vals))
bins = np.linspace(lo, hi, 61)
counts, edges = np.histogram(vals, bins=bins)
hist = pd.DataFrame({
    "bin_start": edges[:-1],
    "bin_end": edges[1:],
    "count": counts,
})
hist["pct_of_samples"] = 100.0 * hist["count"] / hist["count"].sum()
hist["side"] = np.where(
    (hist["bin_start"] + hist["bin_end"]) / 2.0 > THRESHOLD,
    "Above threshold", "Below threshold"
)

pct_above = 100.0 * float((vals > THRESHOLD).mean())
verdict = "SUPPORTED" if ci_lo > THRESHOLD else ("REJECTED" if ci_hi < THRESHOLD else "INCONCLUSIVE")

summary = pd.DataFrame({
    "median": [med],
    "ci_low": [ci_lo],
    "ci_high": [ci_hi],
    "threshold": [THRESHOLD],
    "n_samples": [n],
    "pct_above": [pct_above],
    "verdict": [verdict],
    "y_label": ["Median GPU_POWER_USAGE_AVG"],
})

max_pct = float(hist["pct_of_samples"].max())

base_w, base_h = 620, 300

hist_bars = alt.Chart(hist).mark_bar(opacity=0.75).encode(
    x=alt.X("bin_start:Q", title="GPU_POWER_USAGE_AVG (W), samples with GPU_UTILIZATION_AVG >= 98.5",
            scale=alt.Scale(domain=[lo, hi], nice=False)),
    x2="bin_end:Q",
    y=alt.Y("pct_of_samples:Q", title="% of filtered samples"),
    color=alt.Color("side:N", title="Relative to 221.9125 W",
                    scale=alt.Scale(domain=["Below threshold", "Above threshold"],
                                    range=["#9ecae1", "#f4a582"])),
    tooltip=[alt.Tooltip("bin_start:Q", format=".1f", title="Bin start"),
             alt.Tooltip("bin_end:Q", format=".1f", title="Bin end"),
             alt.Tooltip("count:Q", format=",", title="Samples"),
             alt.Tooltip("pct_of_samples:Q", format=".2f", title="% of samples")],
).properties(width=base_w, height=base_h)

threshold_rule = alt.Chart(summary).mark_rule(color="black", strokeDash=[6, 4], size=2).encode(
    x=alt.X("threshold:Q"),
    tooltip=[alt.Tooltip("threshold:Q", title="Hypothesized threshold (W)", format=".4f")],
)

threshold_text = alt.Chart(summary).mark_text(
    align="left", dx=6, dy=-base_h / 2 + 12, color="black", fontSize=11
).encode(
    x=alt.X("threshold:Q"),
    y=alt.value(0),
    text=alt.Text("threshold:Q", format=".2f"),
)

median_rule = alt.Chart(summary).mark_rule(color="#d62728", size=3).encode(
    x=alt.X("median:Q"),
    tooltip=[alt.Tooltip("median:Q", title="Observed median (W)", format=".3f"),
             alt.Tooltip("ci_low:Q", title="95% CI low", format=".3f"),
             alt.Tooltip("ci_high:Q", title="95% CI high", format=".3f"),
             alt.Tooltip("n_samples:Q", title="N filtered samples", format=","),
             alt.Tooltip("pct_above:Q", title="% samples above threshold", format=".1f")],
)

top = alt.layer(hist_bars, threshold_rule, threshold_text, median_rule)

# --- Bottom panel: median with bootstrap 95% CI vs threshold ---
ci_band = alt.Chart(summary).mark_rule(color="#d62728", size=10, opacity=0.35).encode(
    x=alt.X("ci_low:Q", title="GPU_POWER_USAGE_AVG (W)",
            scale=alt.Scale(domain=[lo, hi], nice=False)),
    x2="ci_high:Q",
    y=alt.Y("y_label:N", title=None),
)

median_pt = alt.Chart(summary).mark_point(size=140, filled=True, color="#d62728").encode(
    x="median:Q",
    y=alt.Y("y_label:N", title=None),
    tooltip=[alt.Tooltip("median:Q", title="Median (W)", format=".3f"),
             alt.Tooltip("ci_low:Q", title="95% CI low", format=".3f"),
             alt.Tooltip("ci_high:Q", title="95% CI high", format=".3f"),
             alt.Tooltip("verdict:N", title="Verdict")],
)

thr_rule2 = alt.Chart(summary).mark_rule(color="black", strokeDash=[6, 4], size=2).encode(
    x="threshold:Q",
)

label = alt.Chart(summary).mark_text(align="left", dx=10, dy=-22, fontSize=12).encode(
    x="median:Q",
    y=alt.Y("y_label:N", title=None),
    text=alt.Text("verdict:N"),
)

bottom = alt.layer(ci_band, thr_rule2, median_pt, label).properties(width=base_w, height=90)

chart = alt.vconcat(top, bottom).properties(
    title=alt.TitleParams(
        text="Is MEDIAN(GPU_POWER_USAGE_AVG | GPU_UTILIZATION_AVG >= 98.5) > 221.9125 W?",
        subtitle=[
            f"Observed median = {med:.2f} W   |   bootstrap 95% CI = [{ci_lo:.2f}, {ci_hi:.2f}] W   |   n = {n:,} filtered samples",
            f"{pct_above:.1f}% of filtered samples exceed the 221.9125 W threshold   ->   hypothesis {verdict}",
        ],
    )
).resolve_scale(x="shared")
