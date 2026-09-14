
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

HOST_OF_INTEREST = "x3001c0s1b0n0"
THRESHOLD = 38.5

# --- Scope: WITHIN EACH(HOST) WHERE HOST = "x3001c0s1b0n0" ---
sub = df.loc[df["HOST"] == HOST_OF_INTEREST, ["HOST", "GPU_TEMPERATURE_AVG"]].dropna()
vals = sub["GPU_TEMPERATURE_AVG"].to_numpy(dtype=float)

n = vals.size
observed_median = float(np.median(vals)) if n > 0 else np.nan

# --- Bootstrap CI for the median (numpy resampling; no external modeling lib needed) ---
rng = np.random.default_rng(0)
B = 1000
if n > 0:
    boot_idx = rng.integers(0, n, size=(B, min(n, 20000)))
    boot_medians = np.median(vals[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot_medians, [2.5, 97.5])
else:
    ci_low, ci_high = np.nan, np.nan

supported = bool(observed_median > THRESHOLD)
ci_supported = bool(ci_low > THRESHOLD)

# --- Histogram data ---
bin_width = 0.5
lo = np.floor(vals.min() / bin_width) * bin_width
hi = np.ceil(vals.max() / bin_width) * bin_width
edges = np.arange(lo, hi + bin_width, bin_width)
counts, _ = np.histogram(vals, bins=edges)
hist = pd.DataFrame({
    "temp_start": edges[:-1],
    "temp_end": edges[1:],
    "count": counts,
})
hist["side"] = np.where(hist["temp_start"] >= THRESHOLD, "at or above 38.5", "below 38.5")
hist["pct_of_samples"] = 100.0 * hist["count"] / max(counts.sum(), 1)

max_count = float(hist["count"].max()) if len(hist) else 1.0

bars = alt.Chart(hist).mark_bar().encode(
    x=alt.X("temp_start:Q", title="GPU_TEMPERATURE_AVG (deg C)",
            scale=alt.Scale(domain=[float(lo), float(hi)])),
    x2="temp_end:Q",
    y=alt.Y("count:Q", title="Number of samples"),
    color=alt.Color("side:N", title="Relative to threshold",
                    scale=alt.Scale(domain=["below 38.5", "at or above 38.5"],
                                    range=["#9ecae1", "#fc9272"])),
    tooltip=[alt.Tooltip("temp_start:Q", title="bin start"),
             alt.Tooltip("temp_end:Q", title="bin end"),
             alt.Tooltip("count:Q", title="samples"),
             alt.Tooltip("pct_of_samples:Q", title="% of samples", format=".2f")],
)

summary = pd.DataFrame({
    "observed_median": [observed_median],
    "threshold": [THRESHOLD],
    "ci_low": [ci_low],
    "ci_high": [ci_high],
    "n_samples": [n],
    "band_y": [max_count * 1.05],
})

threshold_rule = alt.Chart(summary).mark_rule(
    color="black", strokeDash=[6, 4], size=2
).encode(
    x=alt.X("threshold:Q"),
    tooltip=[alt.Tooltip("threshold:Q", title="Hypothesized threshold")],
)

median_rule = alt.Chart(summary).mark_rule(color="#d62728", size=3).encode(
    x=alt.X("observed_median:Q"),
    tooltip=[alt.Tooltip("observed_median:Q", title="Observed median", format=".3f"),
             alt.Tooltip("n_samples:Q", title="n samples")],
)

ci_band = alt.Chart(summary).mark_rule(color="#d62728", size=8, opacity=0.5).encode(
    x=alt.X("ci_low:Q"),
    x2=alt.X2("ci_high:Q"),
    y=alt.Y("band_y:Q"),
    tooltip=[alt.Tooltip("ci_low:Q", title="Bootstrap 95% CI low", format=".3f"),
             alt.Tooltip("ci_high:Q", title="Bootstrap 95% CI high", format=".3f")],
)

label_text = (
    f"MEDIAN = {observed_median:.2f} vs 38.5  ->  "
    f"{'SUPPORTED' if supported else 'NOT SUPPORTED'}   |   "
    f"bootstrap 95% CI [{ci_low:.2f}, {ci_high:.2f}] "
    f"({'excludes' if ci_supported else 'includes/below'} threshold)   |   n = {n:,}"
)
summary["label"] = label_text
summary["label_x"] = float(lo)
summary["label_y"] = max_count * 1.15

label = alt.Chart(summary).mark_text(align="left", color="black", fontSize=12).encode(
    x=alt.X("label_x:Q"),
    y=alt.Y("label_y:Q"),
    text=alt.Text("label:N"),
)

chart = (bars + threshold_rule + median_rule + ci_band + label).properties(
    width=760,
    height=340,
    title=f"GPU_TEMPERATURE_AVG distribution for HOST = {HOST_OF_INTEREST}: is the median > 38.5?",
)
