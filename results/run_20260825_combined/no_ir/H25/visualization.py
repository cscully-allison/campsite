
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

x = pd.to_numeric(df["REQUESTED_CORE_HOURS"], errors="coerce").dropna()

# --- Key summary statistics of the distribution ---
q1 = float(x.quantile(0.25))
med = float(x.quantile(0.50))
q3 = float(x.quantile(0.75))
mx = float(x.max())
ratio = mx / q3 if q3 > 0 else np.nan

# --- Empirical tail: fraction of jobs exceeding a grid of thresholds (log-log survival) ---
pos = x[x > 0]
n_pos = len(pos)
thresholds = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 120)
surv = np.array([(pos > t).mean() for t in thresholds])
tail = pd.DataFrame({"threshold": thresholds, "survival": surv})
tail = tail[tail["survival"] > 0]

# --- Reference: exponential (light-tailed) distribution with same mean, survival curve ---
lam = 1.0 / pos.mean()
tail["exponential_reference"] = np.exp(-lam * tail["threshold"])
tail_long = tail.melt(
    id_vars="threshold",
    value_vars=["survival", "exponential_reference"],
    var_name="curve",
    value_name="prob",
)
tail_long["curve"] = tail_long["curve"].map(
    {"survival": "Empirical survival P(X > t)", "exponential_reference": "Exponential (light-tail) reference"}
)
tail_long = tail_long[tail_long["prob"] > 1e-7]

base = alt.Chart(tail_long).mark_line().encode(
    x=alt.X("threshold:Q", scale=alt.Scale(type="log"),
            title="Threshold t  (REQUESTED_CORE_HOURS, log scale)"),
    y=alt.Y("prob:Q", scale=alt.Scale(type="log"),
            title="P(X > t)  (log scale)"),
    color=alt.Color("curve:N", title=""),
    tooltip=[alt.Tooltip("threshold:Q", format=".4g"), alt.Tooltip("prob:Q", format=".3e"),
             alt.Tooltip("curve:N")],
)

# --- Rules marking Q3 and max, which define the heavy-tail criterion ---
marks = pd.DataFrame({
    "value": [q3, mx],
    "label": [f"Q3 = {q3:,.2f}", f"max = {mx:,.0f}"],
})
rules = alt.Chart(marks).mark_rule(strokeDash=[6, 4], color="black").encode(
    x="value:Q",
    tooltip=[alt.Tooltip("label:N")],
)
rule_text = alt.Chart(marks).mark_text(
    align="left", dx=4, dy=-5, angle=270, fontSize=11
).encode(
    x="value:Q",
    y=alt.value(20),
    text="label:N",
)

verdict = "HEAVY-TAILED" if ratio > 10000 else "NOT heavy-tailed"
ann = pd.DataFrame({
    "txt": [f"max / Q3 = {mx:,.0f} / {q3:,.2f} = {ratio:,.0f}  ->  {verdict} (criterion: > 10,000)",
            f"median = {med:,.2f}   IQR = {q3 - q1:,.2f}   n(>0) = {n_pos:,}"]
})
ann["y_pos"] = [1.0, 0.85]
labels = alt.Chart(ann).mark_text(align="left", fontSize=12, dx=5).encode(
    x=alt.value(5),
    y=alt.Y("y_pos:Q", scale=alt.Scale(domain=[0, 1.15]), axis=None),
    text="txt:N",
)

chart = alt.layer(base + rules + rule_text).properties(
    width=620, height=360,
    title="Tail behavior of REQUESTED_CORE_HOURS: empirical survival vs. exponential reference"
) & labels.properties(width=620, height=60)
