
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

THRESHOLD = 327.11104
CRIT = 1.959963984540054  # 95% normal critical value

# --- Data: strictly positive requested core hours above the specified threshold ---
x = df["REQUESTED_CORE_HOURS"]
x = pd.to_numeric(x, errors="coerce")
x = x[(x > 0) & (x > THRESHOLD)].dropna().values
x = np.sort(x)[::-1]  # descending order statistics
n = len(x)

logx = np.log(x)

# --- Hill estimator sweep over tail sizes k ---
# Hill(k) = (1/k) * sum_{i=1..k} log(X_(i)) - log(X_(k+1))
k_max = max(10, min(n - 1, int(n)))  # use as much of the tail as available
ks = np.unique(np.round(np.geomspace(10, k_max, num=250)).astype(int))
ks = ks[ks < n]

cumlog = np.cumsum(logx)
hill = np.array([cumlog[k - 1] / k - logx[k] for k in ks])
se = hill / np.sqrt(ks)          # asymptotic SE of Hill estimator
ci_lo = hill - CRIT * se
ci_hi = hill + CRIT * se

hill_df = pd.DataFrame({
    "k_tail_size": ks,
    "tail_fraction_pct": 100.0 * ks / n,
    "threshold_value": x[ks],
    "hill_index": hill,
    "ci_lower": ci_lo,
    "ci_upper": ci_hi,
})
hill_df["ci_upper_below_2"] = hill_df["ci_upper"] < 2
hill_df["Supports hypothesis"] = np.where(
    hill_df["ci_upper_below_2"],
    "CI upper < 2 (supports: heavy tail, infinite variance)",
    "CI upper >= 2 (inconclusive / not supported)",
)

color_scale = alt.Scale(
    domain=[
        "CI upper < 2 (supports: heavy tail, infinite variance)",
        "CI upper >= 2 (inconclusive / not supported)",
    ],
    range=["#1b7837", "#b2182b"],
)

base = alt.Chart(hill_df)

band = base.mark_area(opacity=0.25, color="#4a7fb5").encode(
    x=alt.X("k_tail_size:Q",
            scale=alt.Scale(type="log"),
            title="k = number of largest order statistics used (log scale)"),
    y=alt.Y("ci_lower:Q", title="Hill tail index estimate (with 95% CI)"),
    y2=alt.Y2("ci_upper:Q"),
)

line = base.mark_line(color="#22447a", strokeWidth=2).encode(
    x=alt.X("k_tail_size:Q", scale=alt.Scale(type="log")),
    y=alt.Y("hill_index:Q"),
)

pts = base.mark_point(filled=True, size=35).encode(
    x=alt.X("k_tail_size:Q", scale=alt.Scale(type="log")),
    y=alt.Y("hill_index:Q"),
    color=alt.Color("Supports hypothesis:N", scale=color_scale,
                    legend=alt.Legend(title="Decision at 95% confidence",
                                      orient="bottom", columns=1)),
    tooltip=[
        alt.Tooltip("k_tail_size:Q", title="k (tail size)"),
        alt.Tooltip("tail_fraction_pct:Q", title="% of tail sample", format=".2f"),
        alt.Tooltip("threshold_value:Q", title="cut-off core-hours", format=",.1f"),
        alt.Tooltip("hill_index:Q", title="Hill index", format=".3f"),
        alt.Tooltip("ci_lower:Q", title="CI lower", format=".3f"),
        alt.Tooltip("ci_upper:Q", title="CI upper", format=".3f"),
    ],
)

ref = alt.Chart(pd.DataFrame({"y": [2.0]})).mark_rule(
    color="black", strokeDash=[6, 4], strokeWidth=2
).encode(y="y:Q")

ref_label = alt.Chart(pd.DataFrame({"y": [2.0], "label": ["Hill index = 2 (finite-variance boundary)"]})).mark_text(
    align="left", baseline="bottom", dx=5, dy=-3, fontSize=11, color="black"
).encode(
    x=alt.value(8),
    y="y:Q",
    text="label:N",
)

frac_supporting = float(hill_df["ci_upper_below_2"].mean())
subtitle = (
    f"n = {n:,} jobs with REQUESTED_CORE_HOURS > {THRESHOLD:,.2f}; "
    f"{100*frac_supporting:.0f}% of tail cut-offs give a 95% CI entirely below 2"
)

chart = (band + line + pts + ref + ref_label).properties(
    width=620,
    height=380,
    title=alt.TitleParams(
        text="Hill plot: is the tail index of REQUESTED_CORE_HOURS below 2?",
        subtitle=subtitle,
    ),
).resolve_scale(y="shared")
