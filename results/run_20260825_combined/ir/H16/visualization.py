
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# Hypothesis:
#   LET @e.slope_diff_ci := confidence_interval(
#         segmented_regression([LOG1P(NODES_REQUESTED)], [LOG1P(RUNTIME_SECONDS)]))
#   IN MAX(@e.slope_diff_ci) < 0
#
# i.e. in a piecewise (segmented / broken-stick) regression of
# log1p(RUNTIME_SECONDS) on log1p(NODES_REQUESTED), the CHANGE in slope
# after the breakpoint has a confidence interval whose UPPER bound is < 0
# (the relationship becomes significantly *less* steep / negative after
# the knot).
# ---------------------------------------------------------------

d = df[["NODES_REQUESTED", "RUNTIME_SECONDS"]].copy()
d = d.replace([np.inf, -np.inf], np.nan).dropna()
d = d[(d["NODES_REQUESTED"] >= 0) & (d["RUNTIME_SECONDS"] >= 0)]

d["x"] = np.log1p(d["NODES_REQUESTED"].astype(float))
d["y"] = np.log1p(d["RUNTIME_SECONDS"].astype(float))

# ---- grid search for the breakpoint (knot) that minimises SSR ----
lo, hi = np.quantile(d["x"], [0.10, 0.90])
candidate_knots = np.unique(np.round(np.linspace(lo, hi, 25), 4))

best = None
for k in candidate_knots:
    X = pd.DataFrame({
        "x": d["x"],
        "hinge": np.maximum(d["x"] - k, 0.0),
    })
    X = sm.add_constant(X, has_constant="add")
    m = sm.OLS(d["y"].values, X.values).fit()
    if (best is None) or (m.ssr < best[1].ssr):
        best = (k, m, X)

knot, model, Xbest = best

# slope1 = coefficient on x ; slope change = coefficient on hinge
b = model.params
se = model.bse
ci = model.conf_int(alpha=0.05)

slope1 = float(b[1])
slope_diff = float(b[2])
diff_lo, diff_hi = float(ci[2][0]), float(ci[2][1])
slope2 = slope1 + slope_diff
p_diff = float(model.pvalues[2])

hypothesis_supported = diff_hi < 0

# ---------------------------------------------------------------
# Panel A data: binned scatter of the observed relationship
# ---------------------------------------------------------------
nbins = 60
edges = np.linspace(d["x"].min(), d["x"].max(), nbins + 1)
d["bin"] = pd.cut(d["x"], bins=edges, include_lowest=True)
binned = (
    d.groupby("bin", observed=True)
     .agg(x_mid=("x", "mean"), y_mean=("y", "mean"), n=("y", "size"))
     .reset_index(drop=True)
)
binned["Nodes requested"] = np.expm1(binned["x_mid"]).round(1)
binned["Mean runtime seconds"] = np.expm1(binned["y_mean"]).round(1)
binned = binned.rename(columns={
    "x_mid": "log1p nodes requested",
    "y_mean": "log1p runtime seconds",
    "n": "n jobs",
})

# fitted segmented line
xs = np.linspace(d["x"].min(), d["x"].max(), 200)
fit = pd.DataFrame({
    "log1p nodes requested": xs,
    "log1p runtime seconds": b[0] + b[1] * xs + b[2] * np.maximum(xs - knot, 0.0),
})
fit["Segment"] = np.where(fit["log1p nodes requested"] <= knot,
                          "Segment 1 (below knot)", "Segment 2 (above knot)")

points = alt.Chart(binned).mark_point(filled=True, color="#4c78a8", opacity=0.6).encode(
    x=alt.X("log1p nodes requested:Q", title="log1p(NODES_REQUESTED)"),
    y=alt.Y("log1p runtime seconds:Q", title="log1p(RUNTIME_SECONDS)"),
    size=alt.Size("n jobs:Q", title="jobs in bin", scale=alt.Scale(range=[20, 350])),
    tooltip=["log1p nodes requested:Q", "log1p runtime seconds:Q", "n jobs:Q",
             "Nodes requested:Q", "Mean runtime seconds:Q"],
)

fitline = alt.Chart(fit).mark_line(strokeWidth=3).encode(
    x="log1p nodes requested:Q",
    y="log1p runtime seconds:Q",
    color=alt.Color("Segment:N", title="Fitted segment",
                    scale=alt.Scale(range=["#f58518", "#54a24b"])),
    detail="Segment:N",
)

knot_rule = alt.Chart(pd.DataFrame({"k": [knot]})).mark_rule(
    strokeDash=[6, 4], color="black").encode(x="k:Q")

knot_label = alt.Chart(pd.DataFrame({
    "k": [knot],
    "lab": [f"knot = {knot:.2f}  (~{np.expm1(knot):.0f} nodes)"],
    "yy": [float(d["y"].max())],
})).mark_text(align="left", dx=5, fontSize=11).encode(
    x="k:Q", y="yy:Q", text="lab:N")

panelA = (points + fitline + knot_rule + knot_label).properties(
    width=430, height=280,
    title="Segmented regression: log1p(runtime) vs log1p(nodes requested)")

# ---------------------------------------------------------------
# Panel B: the 95% CI of the slope change (the actual hypothesis test)
# ---------------------------------------------------------------
ci_df = pd.DataFrame({
    "Parameter": ["Slope change at knot"],
    "estimate": [slope_diff],
    "ci_low": [diff_lo],
    "ci_high": [diff_hi],
    "Supported": ["CI upper bound < 0 (supported)" if hypothesis_supported
                  else "CI upper bound >= 0 (not supported)"],
    "Slope below knot": [round(slope1, 4)],
    "Slope above knot": [round(slope2, 4)],
    "p value": [p_diff],
})

ci_bar = alt.Chart(ci_df).mark_rule(strokeWidth=4).encode(
    y=alt.Y("Parameter:N", title=None),
    x=alt.X("ci_low:Q", title="Change in slope after knot (95% CI)"),
    x2="ci_high:Q",
    color=alt.Color("Supported:N", title="Hypothesis verdict",
                    scale=alt.Scale(range=["#d62728", "#2ca02c"])),
    tooltip=["estimate:Q", "ci_low:Q", "ci_high:Q", "p value:Q",
             "Slope below knot:Q", "Slope above knot:Q", "Supported:N"],
)

ci_pt = alt.Chart(ci_df).mark_point(filled=True, size=120, color="black").encode(
    y="Parameter:N", x="estimate:Q",
    tooltip=["estimate:Q", "ci_low:Q", "ci_high:Q", "p value:Q"],
)

zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(
    color="black", strokeDash=[4, 4]).encode(x="z:Q")

ci_text = alt.Chart(ci_df).mark_text(align="left", dx=0, dy=-28, fontSize=12).encode(
    y="Parameter:N",
    x="ci_low:Q",
    text=alt.Text("label:N"),
).transform_calculate(
    label=(f"'slope change = {slope_diff:.3f}  "
           f"[{diff_lo:.3f}, {diff_hi:.3f}],  p = {p_diff:.3g}'")
)

panelB = (ci_bar + ci_pt + zero + ci_text).properties(
    width=430, height=110,
    title="Test of MAX(CI of slope change) < 0")

chart = alt.vconcat(panelA, panelB).resolve_scale(color="independent").properties(
    title=("Does the log-runtime vs log-nodes slope drop after the breakpoint? "
           f"Verdict: {'SUPPORTED' if hypothesis_supported else 'NOT SUPPORTED'}")
)
