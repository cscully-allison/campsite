
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

THRESH = 327.11104

x = pd.to_numeric(df["REQUESTED_CORE_HOURS"], errors="coerce").dropna()
x = x[x > 0]
exc = np.sort(x[x > THRESH].values)

# ---- Hill estimator at the stated threshold ----
k = exc.size
logs = np.log(exc / THRESH)
hill_gamma = logs.mean()                 # tail index gamma = 1/alpha
alpha_hat = 1.0 / hill_gamma
# Asymptotic SE of gamma is gamma/sqrt(k)  ->  delta-method SE for alpha = alpha/sqrt(k)
se_alpha = alpha_hat / np.sqrt(k)
ci_lo = alpha_hat - 1.96 * se_alpha
ci_hi = alpha_hat + 1.96 * se_alpha

# ---- Hill plot: alpha as a function of number of top order statistics k ----
xs = np.sort(x.values)[::-1]             # descending
kmax = min(int(k), xs.size - 1)
ks = np.unique(np.round(np.geomspace(25, kmax, 250)).astype(int))
logx = np.log(xs)
cs = np.cumsum(logx)
rows = []
for kk in ks:
    g = cs[kk - 1] / kk - logx[kk]       # Hill gamma using k upper order stats
    if g <= 0:
        continue
    a = 1.0 / g
    s = a / np.sqrt(kk)
    rows.append({
        "k": int(kk),
        "threshold": float(xs[kk]),
        "alpha": a,
        "lo": a - 1.96 * s,
        "hi": a + 1.96 * s,
    })
hill = pd.DataFrame(rows)

band = alt.Chart(hill).mark_area(opacity=0.25, color="#4c78a8").encode(
    x=alt.X("k:Q", scale=alt.Scale(type="log"), title="k = number of top order statistics used"),
    y=alt.Y("lo:Q", title="Hill tail index alpha (= 1/gamma)", scale=alt.Scale(zero=False)),
    y2="hi:Q",
    tooltip=["k", "threshold", "alpha", "lo", "hi"],
)

line = alt.Chart(hill).mark_line(color="#4c78a8").encode(
    x=alt.X("k:Q", scale=alt.Scale(type="log")),
    y="alpha:Q",
    tooltip=["k", "threshold", "alpha", "lo", "hi"],
)

ref2 = alt.Chart(pd.DataFrame({"y": [2.0]})).mark_rule(
    color="red", strokeDash=[6, 4]
).encode(y="y:Q")

pt = pd.DataFrame({
    "k": [k], "alpha": [alpha_hat], "lo": [ci_lo], "hi": [ci_hi],
    "label": [f"threshold={THRESH:.2f}, k={k}: alpha={alpha_hat:.3f} "
              f"[{ci_lo:.3f}, {ci_hi:.3f}] -> "
              f"{'SUPPORTS (CI upper < 2)' if ci_hi < 2 else 'DOES NOT SUPPORT (CI upper >= 2)'}"]
})

focus_pt = alt.Chart(pt).mark_point(color="black", size=90, filled=True).encode(
    x="k:Q", y="alpha:Q", tooltip=["k", "alpha", "lo", "hi"]
)
focus_err = alt.Chart(pt).mark_rule(color="black", size=2).encode(
    x="k:Q", y="lo:Q", y2="hi:Q"
)
label = alt.Chart(pt).mark_text(
    align="left", dx=-260, dy=-10, fontSize=12, color="black"
).encode(x="k:Q", y="hi:Q", text="label:N")

chart = (band + line + ref2 + focus_err + focus_pt + label).properties(
    width=650, height=380,
    title="Hill estimator of Pareto tail index for REQUESTED_CORE_HOURS (threshold 327.11104), 95% CI vs alpha = 2"
)
