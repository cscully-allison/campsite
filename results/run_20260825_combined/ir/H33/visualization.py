
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

col = "GPU_UTILIZATION_AVG"
THRESHOLD = 90.0

vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()

# --- Observed quartiles / IQR -------------------------------------------------
p25 = float(np.percentile(vals, 25))
p75 = float(np.percentile(vals, 75))
iqr = p75 - p25

# --- Bootstrap CI for the IQR -------------------------------------------------
rng = np.random.default_rng(0)
n = vals.shape[0]
sample_n = int(min(n, 200_000))          # cap per-resample size for tractability
n_boot = 300
boot = np.empty(n_boot, dtype=float)
for i in range(n_boot):
    idx = rng.integers(0, n, sample_n)
    s = vals[idx]
    boot[i] = np.percentile(s, 75) - np.percentile(s, 25)
ci_lo = float(np.percentile(boot, 2.5))
ci_hi = float(np.percentile(boot, 97.5))

supported = iqr >= THRESHOLD
verdict = "SUPPORTED" if supported else "NOT SUPPORTED"

# --- Histogram of the distribution (binned to 2-unit bins) --------------------
bin_edges = np.arange(0, 102, 2.0)
counts, edges = np.histogram(vals, bins=bin_edges)
hist_df = pd.DataFrame({
    "bin_start": edges[:-1],
    "bin_end": edges[1:],
    "count": counts,
})
hist_df["pct_of_samples"] = 100.0 * hist_df["count"] / hist_df["count"].sum()
hist_df["region"] = np.where(
    (hist_df["bin_start"] >= p25) & (hist_df["bin_end"] <= p75),
    "Within IQR (middle 50%)", "Outside IQR"
)

max_pct = float(hist_df["pct_of_samples"].max())

hist = alt.Chart(hist_df).mark_bar().encode(
    x=alt.X("bin_start:Q", title="GPU_UTILIZATION_AVG (%)",
            scale=alt.Scale(domain=[0, 100])),
    x2="bin_end:Q",
    y=alt.Y("pct_of_samples:Q", title="Percent of samples (%)"),
    color=alt.Color("region:N",
                    scale=alt.Scale(domain=["Within IQR (middle 50%)", "Outside IQR"],
                                    range=["#4c78a8", "#c9d3e0"]),
                    legend=alt.Legend(title="Region")),
    tooltip=[alt.Tooltip("bin_start:Q", title="Bin start"),
             alt.Tooltip("bin_end:Q", title="Bin end"),
             alt.Tooltip("count:Q", title="Samples", format=","),
             alt.Tooltip("pct_of_samples:Q", title="% of samples", format=".2f")]
)

# --- Quartile rules -----------------------------------------------------------
q_df = pd.DataFrame({
    "value": [p25, p75],
    "label": ["P25 = %.2f" % p25, "P75 = %.2f" % p75],
})
q_rules = alt.Chart(q_df).mark_rule(color="black", strokeDash=[5, 4], size=2).encode(
    x="value:Q",
    tooltip=[alt.Tooltip("label:N", title="Quartile")]
)
q_text = alt.Chart(q_df).mark_text(dy=-4, align="left", dx=4, fontSize=11).encode(
    x="value:Q",
    y=alt.value(10),
    text="label:N"
)

# --- IQR span vs. required 90-wide span --------------------------------------
span_df = pd.DataFrame({
    "start": [p25, p25],
    "end": [p75, p25 + THRESHOLD],
    "y": [max_pct * 1.14, max_pct * 1.06],
    "what": ["Observed IQR = %.2f" % iqr, "Required width = %.0f" % THRESHOLD],
})
spans = alt.Chart(span_df).mark_rule(size=6, opacity=0.85).encode(
    x="start:Q", x2="end:Q", y="y:Q",
    color=alt.Color("what:N",
                    scale=alt.Scale(
                        domain=["Observed IQR = %.2f" % iqr,
                                "Required width = %.0f" % THRESHOLD],
                        range=["#e45756", "#54a24b"]),
                    legend=alt.Legend(title="Span")),
    tooltip=[alt.Tooltip("what:N", title="Span"),
             alt.Tooltip("start:Q", format=".2f"),
             alt.Tooltip("end:Q", format=".2f")]
)
span_labels = alt.Chart(span_df).mark_text(dy=-9, fontSize=11, align="left").encode(
    x="start:Q", y="y:Q", text="what:N"
)

# --- Bootstrap 95% CI for the IQR --------------------------------------------
ci_df = pd.DataFrame({
    "start": [p25 + ci_lo - iqr + iqr - (iqr - ci_lo)],  # placeholder, set below
})
ci_df = pd.DataFrame({
    "lo": [p25 + ci_lo],
    "hi": [p25 + ci_hi],
    "y": [max_pct * 1.22],
    "label": ["Bootstrap 95%% CI for IQR: [%.2f, %.2f]" % (ci_lo, ci_hi)],
})
ci_rule = alt.Chart(ci_df).mark_rule(size=3, color="#333333").encode(
    x="lo:Q", x2="hi:Q", y="y:Q",
    tooltip=[alt.Tooltip("label:N", title="CI")]
)
ci_text = alt.Chart(ci_df).mark_text(dy=-9, fontSize=11, align="left").encode(
    x="lo:Q", y="y:Q", text="label:N"
)

# --- Verdict annotation -------------------------------------------------------
verdict_df = pd.DataFrame({
    "x": [2.0],
    "y": [max_pct * 1.32],
    "msg": ["IQR(GPU_UTILIZATION_AVG) = %.2f  >= 90 ?  %s   (95%% CI [%.2f, %.2f])"
            % (iqr, verdict, ci_lo, ci_hi)],
})
verdict_text = alt.Chart(verdict_df).mark_text(
    align="left", fontSize=13, fontWeight="bold",
    color="#1a7a1a" if supported else "#a11d1d"
).encode(x="x:Q", y="y:Q", text="msg:N")

chart = (hist + q_rules + q_text + spans + span_labels + ci_rule + ci_text + verdict_text).properties(
    width=760, height=380,
    title="Hypothesis: PERCENTILE(GPU_UTILIZATION_AVG, 0.75) - PERCENTILE(GPU_UTILIZATION_AVG, 0.25) >= 90"
).resolve_scale(color="independent")
