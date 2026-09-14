
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# 1. Build the daily series: median queue_wait per submission day
# ---------------------------------------------------------------
d = df[["submit_time", "queue_wait"]].copy()
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d = d.dropna(subset=["queue_wait"])
d["date"] = pd.to_datetime(d["submit_time"], utc=True, errors="coerce").dt.tz_localize(None).dt.floor("D")
d = d.dropna(subset=["date"])

daily = (d.groupby("date", as_index=False)["queue_wait"]
           .median()
           .rename(columns={"queue_wait": "median_wait"})
           .sort_values("date")
           .reset_index(drop=True))

# regular daily grid, interpolate small gaps
daily = (daily.set_index("date")
              .asfreq("D")
              .interpolate(limit_direction="both")
              .reset_index())

# log transform (waits are strongly right-skewed)
daily["y"] = np.log1p(daily["median_wait"])
y = daily["y"].to_numpy(dtype=float)
n = len(y)

# ---------------------------------------------------------------
# 2. Fit 1-regime (Gaussian iid) baseline and 2-regime HMM
# ---------------------------------------------------------------
mu1 = float(y.mean())
sig2_1 = float(np.var(y, ddof=0))   # MLE variance
k1 = 2                               # mean + variance
ll1 = -0.5 * np.log(2 * np.pi * sig2_1) - (y - mu1) ** 2 / (2 * sig2_1)

mod2 = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
res2 = mod2.fit(em_iter=50, search_reps=20)

# ---------------------------------------------------------------
# 3. Pointwise log-likelihood -> WAIC-style information criterion
#    (plug-in / "WAIC1"-flavoured: -2*sum(log p_i) + 2*p_eff,
#     with p_eff approximated by the number of estimated parameters
#     via an effective-parameter penalty from the pointwise lppd)
# --------------------------------------------------------------
def pointwise_ll_2(res, y):
    # marginal (filtered-predicted) density per observation from the HMM
    p = np.asarray(res.filtered_marginal_probabilities)
    if p.shape[0] != len(y):
        p = p.T
    mus = np.array([res.params[0], res.params[1]])
    sig2s = np.array([res.params[-2], res.params[-1]])
    dens = np.zeros(len(y))
    for k in range(2):
        comp = np.exp(-0.5 * np.log(2 * np.pi * sig2s[k])
                      - (y - mus[k]) ** 2 / (2 * sig2s[k]))
        dens += p[:, k] * comp
    dens = np.clip(dens, 1e-300, None)
    return np.log(dens)

ll2 = pointwise_ll_2(res2, y)

k2 = len(res2.params)

# WAIC approximated as -2*lppd + 2*p_eff with p_eff = number of free parameters
waic1 = -2.0 * ll1.sum() + 2.0 * k1
waic2 = -2.0 * ll2.sum() + 2.0 * k2
delta = waic1 - waic2

# Standard error of the WAIC difference from pointwise contributions
diff_pw = -2.0 * ll1 - (-2.0 * ll2)          # per-day WAIC contribution difference
se_delta = np.sqrt(n) * np.std(diff_pw, ddof=1)
lo, hi = delta - 1.96 * se_delta, delta + 1.96 * se_delta

# ---------------------------------------------------------------
# 4. Assemble plotting data
# ---------------------------------------------------------------
smp = np.asarray(res2.smoothed_marginal_probabilities)
if smp.shape[0] != n:
    smp = smp.T
mus = np.array([res2.params[0], res2.params[1]])
hi_state = int(np.argmax(mus))
daily["prob_high_regime"] = smp[:, hi_state]
daily["regime"] = np.where(daily["prob_high_regime"] > 0.5,
                           "High wait regime", "Low wait regime")

# Panel A data: observed series coloured by inferred regime
panel_a = daily[["date", "median_wait", "y", "prob_high_regime", "regime"]].copy()

# Panel B data: WAIC comparison
waic_df = pd.DataFrame({
    "model": ["1 regime baseline", "2 regime HMM"],
    "WAIC": [waic1, waic2],
    "n_params": [k1, k2],
})

verdict = ("SUPPORTED: dWAIC >= 10" if delta >= 10 else "NOT SUPPORTED: dWAIC < 10")
summary_text = (f"WAIC(1) = {waic1:.1f}   WAIC(2) = {waic2:.1f}   "
                f"dWAIC = {delta:.1f} (95% CI {lo:.1f} to {hi:.1f})   ->   {verdict}")

# ---------------------------------------------------------------
# 5. Chart (layer first, then concat -- no faceting of layers)
# ---------------------------------------------------------------
base_a = alt.Chart(panel_a)

line_a = base_a.mark_line(color="#888888", strokeWidth=1).encode(
    x=alt.X("date:T", title="Submission date"),
    y=alt.Y("y:Q", title="log(1 + daily median queue wait, s)"),
)

pts_a = base_a.mark_point(filled=True, size=28).encode(
    x="date:T",
    y="y:Q",
    color=alt.Color("prob_high_regime:Q",
                    title="P(high-wait regime)",
                    scale=alt.Scale(scheme="redyellowblue", reverse=True, domain=[0, 1])),
    tooltip=[alt.Tooltip("date:T", title="Date"),
             alt.Tooltip("median_wait:Q", title="Median wait (s)", format=",.0f"),
             alt.Tooltip("prob_high_regime:Q", title="P(high regime)", format=".2f"),
             alt.Tooltip("regime:N", title="Assigned regime")],
)

panelA = (line_a + pts_a).properties(
    width=760, height=230,
    title="A. Daily median queue wait with smoothed 2-regime HMM state probabilities"
)

bars_b = alt.Chart(waic_df).mark_bar(size=40).encode(
    x=alt.X("WAIC:Q", title="WAIC (lower = better)",
            scale=alt.Scale(zero=False,
                            domain=[min(waic1, waic2) - 0.15 * abs(delta) - 5,
                                    max(waic1, waic2) + 0.15 * abs(delta) + 5])),
    y=alt.Y("model:N", title=None, sort=["1 regime baseline", "2 regime HMM"]),
    color=alt.Color("model:N", legend=None,
                    scale=alt.Scale(range=["#b0b0b0", "#2b6cb0"])),
    tooltip=[alt.Tooltip("model:N"), alt.Tooltip("WAIC:Q", format=".1f"),
             alt.Tooltip("n_params:Q", title="parameters")],
)

labels_b = alt.Chart(waic_df).mark_text(align="left", dx=5, fontSize=11).encode(
    x="WAIC:Q",
    y=alt.Y("model:N", sort=["1 regime baseline", "2 regime HMM"]),
    text=alt.Text("WAIC:Q", format=".1f"),
)

thresh_df = pd.DataFrame({"x": [waic2 + 10], "lab": ["baseline WAIC needed for dWAIC = 10"]})
thresh_rule = alt.Chart(thresh_df).mark_rule(color="firebrick", strokeDash=[5, 4]).encode(
    x="x:Q", tooltip=alt.Tooltip("lab:N", title="Threshold")
)

panelB = (bars_b + labels_b + thresh_rule).properties(
    width=760, height=110,
    title=alt.TitleParams(
        "B. WAIC comparison: two-regime HMM vs one-regime baseline",
        subtitle=summary_text)
)

chart = alt.vconcat(panelA, panelB).resolve_scale(color="independent").properties(
    title="Does a two-regime hidden Markov model beat a one-regime baseline for daily median queue wait?"
)
