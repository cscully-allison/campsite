import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# Hypothesis: MAX(REQUESTED_CORE_HOURS) / PERCENTILE(REQUESTED_CORE_HOURS, 75) > 10000
# ---------------------------------------------------------------

vals = pd.to_numeric(df["REQUESTED_CORE_HOURS"], errors="coerce").dropna()

max_val = float(vals.max())
p75_val = float(np.percentile(vals, 75))
ratio = max_val / p75_val if p75_val != 0 else np.nan
threshold = 10000.0

# ---- Panel A: distribution of REQUESTED_CORE_HOURS (log scale) with MAX and P75 markers
pos = vals[vals > 0]
# log-spaced histogram so the extreme tail is visible
lo, hi = np.log10(pos.min()), np.log10(pos.max())
edges = np.logspace(lo, hi, 60)
counts, _ = np.histogram(pos, bins=edges)
hist = pd.DataFrame({
    "bin_start": edges[:-1],
    "bin_end": edges[1:],
    "count": counts,
})
hist = hist[hist["count"] > 0]

hist_chart = alt.Chart(hist).mark_bar(color="#8FB8DE").encode(
    x=alt.X("bin_start:Q", scale=alt.Scale(type="log"),
            title="REQUESTED_CORE_HOURS (log scale, positive values)"),
    x2="bin_end:Q",
    y=alt.Y("count:Q", scale=alt.Scale(type="log"), title="Number of jobs (log)"),
    tooltip=[alt.Tooltip("bin_start:Q", title="bin start", format=".4g"),
             alt.Tooltip("bin_end:Q", title="bin end", format=".4g"),
             alt.Tooltip("count:Q", title="jobs")]
)

marks_df = pd.DataFrame({
    "statistic": ["P75", "MAX"],
    "value": [p75_val, max_val],
    "label": [f"P75 = {p75_val:,.2f}", f"MAX = {max_val:,.0f}"]
})

rules = alt.Chart(marks_df).mark_rule(size=2).encode(
    x=alt.X("value:Q", scale=alt.Scale(type="log")),
    color=alt.Color("statistic:N",
                    scale=alt.Scale(domain=["P75", "MAX"], range=["#E45756", "#54A24B"]),
                    title="Statistic"),
    tooltip=[alt.Tooltip("statistic:N"), alt.Tooltip("value:Q", format=",.4f")]
)

rule_text = alt.Chart(marks_df).mark_text(
    align="left", dx=4, dy=-6, angle=270, fontSize=11
).encode(
    x=alt.X("value:Q", scale=alt.Scale(type="log")),
    y=alt.value(10),
    text="label:N",
    color=alt.Color("statistic:N",
                    scale=alt.Scale(domain=["P75", "MAX"], range=["#E45756", "#54A24B"]),
                    legend=None)
)

panel_a = (hist_chart + rules + rule_text).properties(
    width=560, height=240,
    title="A. Distribution of REQUESTED_CORE_HOURS with MAX and 75th percentile"
)

# ---- Panel B: the tested ratio vs. the 10,000 threshold
ratio_df = pd.DataFrame({
    "measure": ["Observed ratio MAX / P75", "Hypothesized threshold"],
    "value": [ratio, threshold],
    "kind": ["observed", "threshold"]
})
ratio_df["label"] = ratio_df["value"].map(lambda v: f"{v:,.1f}")

bars = alt.Chart(ratio_df).mark_bar().encode(
    y=alt.Y("measure:N", title=None, sort=["Observed ratio MAX / P75", "Hypothesized threshold"]),
    x=alt.X("value:Q", scale=alt.Scale(type="log"), title="Ratio (log scale)"),
    color=alt.Color("kind:N",
                    scale=alt.Scale(domain=["observed", "threshold"],
                                    range=["#4C78A8", "#BAB0AC"]),
                    title=None),
    tooltip=[alt.Tooltip("measure:N"), alt.Tooltip("value:Q", format=",.2f")]
)

bar_text = alt.Chart(ratio_df).mark_text(align="left", dx=4, fontSize=11).encode(
    y=alt.Y("measure:N", sort=["Observed ratio MAX / P75", "Hypothesized threshold"]),
    x=alt.X("value:Q", scale=alt.Scale(type="log")),
    text="label:N"
)

thr_rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
    color="black", strokeDash=[5, 4]
).encode(x=alt.X("t:Q", scale=alt.Scale(type="log")))

verdict = "SUPPORTED" if ratio > threshold else "NOT SUPPORTED"
verdict_df = pd.DataFrame({
    "txt": [f"MAX/P75 = {ratio:,.1f}  vs  10,000  ->  hypothesis {verdict}"]
})
verdict_text = alt.Chart(verdict_df).mark_text(
    align="left", fontSize=13, fontWeight="bold",
    color="#2A6E3F" if ratio > threshold else "#9E3A32"
).encode(text="txt:N").properties(width=560, height=24)

panel_b = (bars + thr_rule + bar_text).properties(
    width=560, height=110,
    title="B. Observed MAX / P75 ratio vs. hypothesized threshold of 10,000"
)

chart = alt.vconcat(panel_a, panel_b, verdict_text).resolve_scale(
    x="independent", color="independent"
).properties(
    title="Tail-heaviness of requested core hours: MAX(REQUESTED_CORE_HOURS) / P75 > 10,000?"
)
