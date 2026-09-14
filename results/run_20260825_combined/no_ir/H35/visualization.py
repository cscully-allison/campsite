
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---- Build host-hour aggregates ----
d = df[["HOST", "TIMESTAMP", "GPU_UTILIZATION_AVG"]].copy()
d["TIMESTAMP"] = pd.to_datetime(d["TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["TIMESTAMP"])
d["HOUR"] = d["TIMESTAMP"].dt.floor("h")

hh = (
    d.groupby(["HOST", "HOUR"], as_index=False)["GPU_UTILIZATION_AVG"]
    .median()
    .rename(columns={"GPU_UTILIZATION_AVG": "median_util"})
)

# ---- Classify into regimes ----
def regime(v):
    if v <= 5:
        return "Idle edge (<= 5)"
    elif v >= 95:
        return "Saturated edge (>= 95)"
    return "Middle (5 - 95)"

hh["regime"] = hh["median_util"].apply(regime)
hh["is_edge"] = ((hh["median_util"] <= 5) | (hh["median_util"] >= 95)).astype(int)

n = len(hh)
k = int(hh["is_edge"].sum())
p_hat = k / n

# Exact binomial one-sided test: H0 p <= 0.40 vs H1 p > 0.40
ci_low, ci_high = sm.stats.proportion_confint(k, n, alpha=0.05, method="wilson")
pval = sm.stats.binom_test(k, n, prop=0.40, alternative="larger")

# ---- Summary table for plotting ----
counts = (
    hh.groupby("regime", as_index=False)
    .size()
    .rename(columns={"size": "n_host_hours"})
)
counts["share"] = counts["n_host_hours"] / n
counts["group"] = np.where(counts["regime"] == "Middle (5 - 95)", "Non-edge", "Edge")

# stacked-bar summary rows
summary = pd.DataFrame({
    "category": ["All host-hours"] * len(counts),
    "regime": counts["regime"],
    "group": counts["group"],
    "share": counts["share"],
    "n_host_hours": counts["n_host_hours"],
})

edge_share = counts.loc[counts["group"] == "Edge", "share"].sum()

label_df = pd.DataFrame({
    "category": ["All host-hours"],
    "share": [edge_share],
    "label": [
        f"Edge share = {p_hat:.1%}  (95% CI {ci_low:.1%}–{ci_high:.1%});  "
        f"n = {n:,} host-hours;  one-sided binomial p vs 40% = {pval:.3g}"
    ],
})

thresh_df = pd.DataFrame({"thr": [0.40], "lab": ["40% threshold"]})

order_map = {"Idle edge (<= 5)": 0, "Saturated edge (>= 95)": 1, "Middle (5 - 95)": 2}
summary["sort_order"] = summary["regime"].map(order_map)

base = alt.Chart(summary)

bars = base.mark_bar().encode(
    x=alt.X("sum(share):Q", title="Share of host-hours",
            scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    y=alt.Y("category:N", title=None),
    color=alt.Color("regime:N",
                    title="Host-hour regime (median GPU_UTILIZATION_AVG)",
                    scale=alt.Scale(
                        domain=["Idle edge (<= 5)", "Saturated edge (>= 95)", "Middle (5 - 95)"],
                        range=["#4c78a8", "#e45756", "#bab0ac"])),
    order=alt.Order("sort_order:Q"),
    tooltip=[alt.Tooltip("regime:N", title="Regime"),
             alt.Tooltip("n_host_hours:Q", title="Host-hours", format=","),
             alt.Tooltip("share:Q", title="Share", format=".2%")],
)

rule = alt.Chart(thresh_df).mark_rule(color="black", strokeDash=[6, 4], size=2).encode(
    x=alt.X("thr:Q"),
    tooltip=alt.Tooltip("lab:N", title="Hypothesis threshold"),
)

thr_text = alt.Chart(thresh_df).mark_text(
    align="left", dx=5, dy=-55, color="black", fontSize=11
).encode(x=alt.X("thr:Q"), text="lab:N")

annot = alt.Chart(label_df).mark_text(
    align="left", dx=5, dy=45, fontSize=11, color="black"
).encode(x=alt.X("share:Q"), y=alt.Y("category:N"), text="label:N")

chart = (bars + rule + thr_text + annot).properties(
    width=650, height=140,
    title="Do ≥40% of host-hours fall in edge-utilization regimes (median GPU util ≤5 or ≥95)?"
)
