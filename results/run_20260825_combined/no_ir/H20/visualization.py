
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

# ---- Prepare data: COMPLETED jobs only ----
d = df[df["state_simple"] == "COMPLETED"][["cpu_used", "processors_req"]].copy()
d["cpu_used"] = pd.to_numeric(d["cpu_used"], errors="coerce")
d["processors_req"] = pd.to_numeric(d["processors_req"], errors="coerce")
d = d.dropna()
d = d[(d["cpu_used"] >= 0) & (d["processors_req"] >= 0)]

d["log_cpu"] = np.log1p(d["cpu_used"].astype(float))
d["log_proc"] = np.log1p(d["processors_req"].astype(float))

# Subsample for tractable robust fitting / plotting (deterministic)
MAXN = 200000
if len(d) > MAXN:
    d_fit = d.sample(MAXN, random_state=0)
else:
    d_fit = d

X = sm.add_constant(d_fit["log_proc"].values)
y = d_fit["log_cpu"].values

# ---- Robust regression (Huber M-estimator) ----
rlm_res = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
slope = float(rlm_res.params[1])
intercept = float(rlm_res.params[0])
ci = rlm_res.conf_int(alpha=0.05)
lo, hi = float(ci[1, 0]), float(ci[1, 1])

# ---- Binned observed data (median log cpu per binned log processors) ----
d_fit = d_fit.copy()
d_fit["bin"] = pd.cut(d_fit["log_proc"], bins=30)
binned = (
    d_fit.groupby("bin", observed=True)
    .agg(log_proc=("log_proc", "median"),
         log_cpu=("log_cpu", "median"),
         n=("log_cpu", "size"))
    .dropna()
    .reset_index(drop=True)
)

# ---- Fitted robust line with CI band over the x range ----
xs = np.linspace(d_fit["log_proc"].min(), d_fit["log_proc"].max(), 100)
Xp = sm.add_constant(xs)
pred = Xp @ rlm_res.params
cov = rlm_res.cov_params()
se = np.sqrt(np.einsum("ij,jk,ik->i", Xp, np.asarray(cov), Xp))
line_df = pd.DataFrame({
    "log_proc": xs,
    "fit": pred,
    "lo": pred - 1.96 * se,
    "hi": pred + 1.96 * se,
    "slope_one": intercept + 1.0 * xs,   # reference slope = 1 through same intercept
})

pts = alt.Chart(binned).mark_point(filled=True, color="#4c78a8").encode(
    x=alt.X("log_proc:Q", title="log1p(processors_req)"),
    y=alt.Y("log_cpu:Q", title="log1p(cpu_used)"),
    size=alt.Size("n:Q", title="jobs in bin"),
    tooltip=["log_proc:Q", "log_cpu:Q", "n:Q"],
)

band = alt.Chart(line_df).mark_area(opacity=0.3, color="#f58518").encode(
    x="log_proc:Q", y=alt.Y("lo:Q", title="log1p(cpu_used)"), y2="hi:Q"
)

fit_line = alt.Chart(line_df).mark_line(color="#f58518", size=3).encode(
    x="log_proc:Q", y="fit:Q"
)

ref_line = alt.Chart(line_df).mark_line(color="black", strokeDash=[6, 4]).encode(
    x="log_proc:Q", y="slope_one:Q"
)

verdict = "SUPPORTED" if hi < 1 else "NOT SUPPORTED"
label_df = pd.DataFrame({
    "x": [float(np.min(xs))],
    "y": [float(np.nanmax(line_df["slope_one"]))],
    "label": [f"Robust (Huber) slope = {slope:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
              f"| H: CI upper < 1 -> {verdict}  (n={len(d_fit):,})"],
})
txt = alt.Chart(label_df).mark_text(align="left", dy=-8, fontSize=12, color="black").encode(
    x="x:Q", y="y:Q", text="label:T"
)

chart = (band + fit_line + ref_line + pts + txt).properties(
    width=600, height=420,
    title="Robust regression of log1p(cpu_used) on log1p(processors_req), COMPLETED jobs (dashed = slope 1)"
)
