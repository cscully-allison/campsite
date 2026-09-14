
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---- Data prep -------------------------------------------------------------
d = df[["NODES_REQUESTED", "RUNTIME_SECONDS"]].copy()
d = d.replace([np.inf, -np.inf], np.nan).dropna()
d = d[(d["NODES_REQUESTED"] >= 0) & (d["RUNTIME_SECONDS"] >= 0)]
d = d[(d["NODES_REQUESTED"] > 0) & (d["RUNTIME_SECONDS"] > 0)]

d["x"] = np.log1p(d["NODES_REQUESTED"].astype(float))
d["y"] = np.log1p(d["RUNTIME_SECONDS"].astype(float))

# ---- Grid search for the breakpoint (continuous piecewise-linear / hinge) ---
lo, hi = d["x"].quantile(0.10), d["x"].quantile(0.90)
candidates = np.linspace(lo, hi, 40)

best = None
for c in candidates:
    X = pd.DataFrame({
        "x": d["x"],
        "hinge": np.maximum(d["x"] - c, 0.0),
    })
    X = sm.add_constant(X)
    m = sm.OLS(d["y"].values, X.values).fit()
    if best is None or m.ssr < best[1].ssr:
        best = (c, m)

bp, model = best

# ---- Slopes and the slope difference (hinge coefficient) -------------------
b1 = model.params[1]                 # pre-breakpoint slope
delta = model.params[2]              # slope difference (post - pre)
b2 = b1 + delta                      # post-breakpoint slope
ci = model.conf_int(alpha=0.05)
delta_lo, delta_hi = ci[2][0], ci[2][1]
p_delta = model.pvalues[2]

# Post slope CI via linear combination
lc = model.t_test(np.array([0.0, 1.0, 1.0]))
b2_lo, b2_hi = float(lc.conf_int()[0][0]), float(lc.conf_int()[0][1])
lc1 = model.t_test(np.array([0.0, 1.0, 0.0]))
b1_lo, b1_hi = float(lc1.conf_int()[0][0]), float(lc1.conf_int()[0][1])

# ---- Binned observed means for background scatter --------------------------
d["xbin"] = pd.cut(d["x"], bins=60)
binned = d.groupby("xbin", observed=True).agg(
    x=("x", "mean"), y=("y", "mean"), n=("y", "size")
).reset_index(drop=True)

# ---- Fitted segmented line -------------------------------------------------
xg = np.linspace(d["x"].min(), d["x"].max(), 300)
Xg = sm.add_constant(pd.DataFrame({"x": xg, "hinge": np.maximum(xg - bp, 0.0)}))
pred = model.get_prediction(Xg.values).summary_frame(alpha=0.05)
fit = pd.DataFrame({
    "x": xg,
    "fit": pred["mean"].values,
    "lo": pred["mean_ci_lower"].values,
    "hi": pred["mean_ci_upper"].values,
    "segment": np.where(xg <= bp, "Pre-breakpoint", "Post-breakpoint"),
})

# ---- Panel A: data + segmented fit ----------------------------------------
band = alt.Chart(fit).mark_area(opacity=0.3, color="#888888").encode(
    x=alt.X("x:Q", title="log1p(NODES_REQUESTED)"),
    y=alt.Y("lo:Q", title="log1p(RUNTIME_SECONDS)"),
    y2=alt.Y2("hi:Q"),
)

pts = alt.Chart(binned).mark_point(filled=True, color="#4c78a8", opacity=0.7).encode(
    x="x:Q",
    y="y:Q",
    size=alt.Size("n:Q", title="jobs in bin", scale=alt.Scale(range=[10, 250])),
    tooltip=[alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f"),
             alt.Tooltip("n:Q")],
)

line = alt.Chart(fit).mark_line(size=3).encode(
    x="x:Q", y="fit:Q",
    color=alt.Color("segment:N", title="Segment",
                    scale=alt.Scale(domain=["Pre-breakpoint", "Post-breakpoint"],
                                    range=["#e45756", "#54a24b"])),
    tooltip=[alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("fit:Q", format=".2f"), "segment:N"],
)

brk = alt.Chart(pd.DataFrame({"bp": [bp]})).mark_rule(
    strokeDash=[6, 4], color="black").encode(x="bp:Q")

brk_txt = alt.Chart(pd.DataFrame({
    "bp": [bp], "y": [d["y"].max()],
    "label": [f"breakpoint = {bp:.2f}  (nodes ≈ {np.expm1(bp):.0f})"]
})).mark_text(align="left", dx=5, fontSize=11).encode(x="bp:Q", y="y:Q", text="label:N")

panelA = (band + pts + line + brk + brk_txt).properties(
    width=430, height=300,
    title="A. Segmented fit: log1p(runtime) vs log1p(nodes requested)"
)

# ---- Panel B: slope estimates and the slope-difference CI ------------------
est = pd.DataFrame({
    "term": ["Pre-breakpoint slope", "Post-breakpoint slope", "Slope difference (post - pre)"],
    "estimate": [b1, b2, delta],
    "lo": [b1_lo, b2_lo, delta_lo],
    "hi": [b1_hi, b2_hi, delta_hi],
})
est["Supports hypothesis"] = np.where(
    est["term"].eq("Slope difference (post - pre)"),
    np.where(est["hi"] < 0, "CI entirely below 0", "CI includes/above 0"),
    "slope estimate",
)

order = ["Pre-breakpoint slope", "Post-breakpoint slope", "Slope difference (post - pre)"]

rules = alt.Chart(est).mark_rule(size=3).encode(
    y=alt.Y("term:N", sort=order, title=None),
    x=alt.X("lo:Q", title="Slope (change in log1p(runtime) per unit log1p(nodes))"),
    x2="hi:Q",
    color=alt.Color("Supports hypothesis:N",
                    scale=alt.Scale(domain=["slope estimate", "CI entirely below 0",
                                            "CI includes/above 0"],
                                    range=["#4c78a8", "#54a24b", "#e45756"])),
)

dots = alt.Chart(est).mark_point(filled=True, size=110).encode(
    y=alt.Y("term:N", sort=order),
    x="estimate:Q",
    color=alt.Color("Supports hypothesis:N"),
    tooltip=[alt.Tooltip("term:N"), alt.Tooltip("estimate:Q", format=".4f"),
             alt.Tooltip("lo:Q", format=".4f"), alt.Tooltip("hi:Q", format=".4f")],
)

zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(
    strokeDash=[4, 4], color="black").encode(x="z:Q")

labels = alt.Chart(est).mark_text(align="left", dx=8, dy=-12, fontSize=10).encode(
    y=alt.Y("term:N", sort=order),
    x="estimate:Q",
    text=alt.Text("estimate:Q", format=".3f"),
)

panelB = (rules + dots + zero + labels).properties(
    width=430, height=180,
    title=alt.TitleParams(
        text="B. Slopes with 95% CIs",
        subtitle=[f"Slope difference = {delta:.3f}  95% CI [{delta_lo:.3f}, {delta_hi:.3f}]  p = {p_delta:.3g}",
                  ("Hypothesis SUPPORTED: post-breakpoint slope is smaller (CI below 0)"
                   if delta_hi < 0 else
                   "Hypothesis NOT supported: CI for slope difference is not entirely below 0")],
    )
)

chart = alt.vconcat(panelA, panelB).resolve_scale(color="independent").properties(
    title="Does the runtime–nodes log-log relationship flatten after a breakpoint?"
)
