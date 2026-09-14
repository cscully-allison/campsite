
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Extract nonmissing queue_wait ----
qw = pd.to_numeric(pd.Series(df["queue_wait"]), errors="coerce").dropna().astype(float)

q1 = float(qw.quantile(0.25))
med = float(qw.quantile(0.50))
q3 = float(qw.quantile(0.75))
mx = float(qw.max())
p99 = float(qw.quantile(0.99))
p999 = float(qw.quantile(0.999))
ratio = mx / q3 if q3 > 0 else np.inf

# ---- Empirical tail (survival) function on log-log axes ----
# A heavy tail shows as a slowly decaying (near-linear on log-log) survival curve.
pos = qw[qw > 0].to_numpy()
grid = np.unique(np.round(np.logspace(0, np.log10(pos.max()), 300)))
sorted_pos = np.sort(pos)
n = sorted_pos.size
# P(X > x)
counts_le = np.searchsorted(sorted_pos, grid, side="right")
surv = 1.0 - counts_le / n
tail = pd.DataFrame({"queue wait seconds": grid, "survival": surv})
tail = tail[tail["survival"] > 0]

base = alt.Chart(tail)

line = base.mark_line(color="#1f77b4", strokeWidth=2).encode(
    x=alt.X("queue wait seconds:Q",
            scale=alt.Scale(type="log", domain=[1, mx * 1.5]),
            title="Queue wait (seconds, log scale)"),
    y=alt.Y("survival:Q",
            scale=alt.Scale(type="log"),
            title="P(queue wait > x)  (log scale)"),
    tooltip=[alt.Tooltip("queue wait seconds:Q", format=",.0f"),
             alt.Tooltip("survival:Q", format=".2e")],
)

# ---- Reference rules at key quantiles and the max ----
marks = pd.DataFrame({
    "x": [q1, med, q3, p99, p999, mx],
    "label": [f"Q1 = {q1:,.0f}",
              f"median = {med:,.0f}",
              f"Q3 = {q3:,.0f}",
              f"p99 = {p99:,.0f}",
              f"p99.9 = {p999:,.0f}",
              f"max = {mx:,.0f}"],
    "kind": ["quantile", "quantile", "Q3", "quantile", "quantile", "max"],
})

rules = alt.Chart(marks).mark_rule(strokeDash=[4, 4]).encode(
    x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[1, mx * 1.5])),
    color=alt.Color("kind:N",
                    scale=alt.Scale(domain=["quantile", "Q3", "max"],
                                    range=["#999999", "#2ca02c", "#d62728"]),
                    title="reference"),
    tooltip=["label:N"],
)

labels = alt.Chart(marks).mark_text(align="left", dx=3, dy=-5, angle=270, fontSize=10).encode(
    x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[1, mx * 1.5])),
    y=alt.value(12),
    text="label:N",
    color=alt.Color("kind:N",
                    scale=alt.Scale(domain=["quantile", "Q3", "max"],
                                    range=["#999999", "#2ca02c", "#d62728"])),
)

verdict = "SUPPORTED" if ratio > 100 else "NOT SUPPORTED"
ann = pd.DataFrame({
    "x": [1.5],
    "y": [tail["survival"].min()],
    "text": [f"max/Q3 = {mx:,.0f} / {q3:,.0f} = {ratio:,.1f}  ->  >100? {verdict}"
             f"   |   n = {n:,} nonmissing"],
})
ann_text = alt.Chart(ann).mark_text(align="left", baseline="bottom",
                                    fontSize=12, fontWeight="bold",
                                    color="black").encode(
    x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[1, mx * 1.5])),
    y=alt.Y("y:Q", scale=alt.Scale(type="log")),
    text="text:N",
)

chart = (line + rules + labels + ann_text).properties(
    width=650, height=380,
    title=f"Heavy tail check for queue_wait: survival function on log-log axes (max/Q3 = {ratio:,.1f})"
).configure_title(fontSize=14)
