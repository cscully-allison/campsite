
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

d = df[["HOST", "TIMESTAMP", "GPU_UTILIZATION_AVG"]].copy()
d["TIMESTAMP"] = pd.to_datetime(d["TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["TIMESTAMP", "GPU_UTILIZATION_AVG"])
d["HOUR"] = d["TIMESTAMP"].dt.floor("h")

# @e.hh := MEDIAN(GPU_UTILIZATION_AVG) BY EACH(HOST) X EACH(HOUR(TIMESTAMP))
hh = (
    d.groupby(["HOST", "HOUR"], observed=True)["GPU_UTILIZATION_AVG"]
    .median()
    .reset_index(name="median_util")
)

# @e.edge := @e.hh WHERE @e.hh <= 5 OR @e.hh >= 95
hh["is_idle_edge"] = hh["median_util"] <= 5
hh["is_sat_edge"] = hh["median_util"] >= 95
hh["is_edge"] = hh["is_idle_edge"] | hh["is_sat_edge"]
hh["Cell type"] = np.where(
    hh["is_idle_edge"], "Idle edge (<= 5)",
    np.where(hh["is_sat_edge"], "Saturated edge (>= 95)", "Middle (5 - 95)")
)

n_total = len(hh)
edge_fraction = float(hh["is_edge"].mean()) if n_total else np.nan
idle_fraction = float(hh["is_idle_edge"].mean()) if n_total else np.nan
sat_fraction = float(hh["is_sat_edge"].mean()) if n_total else np.nan

color_scale = alt.Scale(
    domain=["Idle edge (<= 5)", "Middle (5 - 95)", "Saturated edge (>= 95)"],
    range=["#1f77b4", "#bbbbbb", "#d62728"],
)

# ---- Panel 1: distribution of host-hour median utilization ----
hist = (
    alt.Chart(hh)
    .mark_bar()
    .encode(
        x=alt.X("median_util:Q", bin=alt.Bin(step=2.5),
                title="Median GPU_UTILIZATION_AVG per HOST x HOUR cell"),
        y=alt.Y("count():Q", title="Number of host-hour cells"),
        color=alt.Color("Cell type:N", scale=color_scale, title="Cell type"),
        tooltip=[
            alt.Tooltip("Cell type:N"),
            alt.Tooltip("count():Q", title="cells"),
            alt.Tooltip("median_util:Q", bin=alt.Bin(step=2.5), title="median util bin"),
        ],
    )
    .properties(width=520, height=260, title="Distribution of host-hour median GPU utilization")
)

cutoffs = pd.DataFrame({"cut": [5.0, 95.0]})
cut_rules = (
    alt.Chart(cutoffs)
    .mark_rule(color="black", strokeDash=[4, 4])
    .encode(x=alt.X("cut:Q"))
)

panel1 = (hist + cut_rules)

# ---- Panel 2: observed edge fraction vs. 0.4 threshold ----
summary = pd.DataFrame({
    "Cell type": ["Idle edge (<= 5)", "Saturated edge (>= 95)"],
    "fraction": [idle_fraction, sat_fraction],
    "order": [0, 1],
})
summary["total_edge_fraction"] = edge_fraction
summary["n_cells"] = n_total

bars = (
    alt.Chart(summary)
    .mark_bar()
    .encode(
        x=alt.X("sum(fraction):Q", title="Fraction of host-hour cells",
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Cell type:N", scale=color_scale, title="Cell type"),
        order=alt.Order("order:Q"),
        tooltip=[
            alt.Tooltip("Cell type:N"),
            alt.Tooltip("fraction:Q", format=".3f", title="component fraction"),
            alt.Tooltip("total_edge_fraction:Q", format=".3f", title="total edge fraction"),
            alt.Tooltip("n_cells:Q", title="total host-hour cells"),
        ],
    )
    .properties(width=520, height=70,
                title="Observed edge fraction  COUNT(@e.edge)/COUNT(@e.hh)  vs. hypothesized >= 0.40")
)

thr = pd.DataFrame({"thr": [0.4]})
thr_rule = (
    alt.Chart(thr)
    .mark_rule(color="black", size=2)
    .encode(x=alt.X("thr:Q"), tooltip=alt.Tooltip("thr:Q", title="threshold"))
)

label_df = pd.DataFrame({
    "x": [min(edge_fraction + 0.02, 0.75)],
    "label": [
        "edge fraction = {:.3f}  ({}) 0.40  -> hypothesis {}".format(
            edge_fraction,
            ">=" if edge_fraction >= 0.4 else "<",
            "SUPPORTED" if edge_fraction >= 0.4 else "NOT SUPPORTED",
        )
    ],
})
thr_label = (
    alt.Chart(label_df)
    .mark_text(align="left", baseline="middle", dy=-28, fontSize=12, fontWeight="bold")
    .encode(x=alt.X("x:Q"), text=alt.Text("label:N"))
)

panel2 = (bars + thr_rule + thr_label)

chart = alt.vconcat(panel1, panel2).resolve_scale(color="shared").properties(
    title="Are host-hour median GPU utilizations concentrated at the extremes (>= 40% of cells)?"
)
