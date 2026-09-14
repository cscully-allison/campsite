
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# 1. Build the daily MEDIAN(queue_wait) series
# ---------------------------------------------------------------
work = df[["submit_time", "queue_wait"]].copy()
work["queue_wait"] = pd.to_numeric(work["queue_wait"], errors="coerce")
work["submit_time"] = pd.to_datetime(work["submit_time"], errors="coerce", utc=True)
work = work.dropna(subset=["submit_time", "queue_wait"])

work["date"] = work["submit_time"].dt.tz_convert("UTC").dt.floor("D").dt.tz_localize(None)

daily = (
    work.groupby("date", as_index=False)
        .agg(median_queue_wait=("queue_wait", "median"),
             n_jobs=("queue_wait", "size"))
        .sort_values("date")
        .reset_index(drop=True)
)

# keep days with a minimally reliable median
daily = daily[daily["n_jobs"] >= 5].reset_index(drop=True)

# regular daily grid (Markov switching needs an ordered, gap-free series)
full_idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
daily = (daily.set_index("date")
              .reindex(full_idx)
              .rename_axis("date")
              .reset_index())
daily["median_queue_wait"] = daily["median_queue_wait"].interpolate(limit_direction="both")

# log scale: queue waits are heavily right-skewed; regimes are on log-wait level
daily["log_median_wait"] = np.log1p(daily["median_queue_wait"])

y = daily["log_median_wait"].to_numpy(dtype=float)

# ---------------------------------------------------------------
# 2. Fit one-regime vs two-regime models, compute WAIC-analogue
# ---------------------------------------------------------------
def waic_from_pointwise(loglike_pointwise, k_params):
    """
    WAIC = -2 * (lppd - p_eff).  For an MLE fit we have no posterior draws,
    so we use the standard information-criterion analogue where the
    effective-parameter penalty is the number of estimated parameters.
    This puts WAIC on the same scale as AIC, so a difference of -10 is
    directly interpretable as strong preference.
    """
    lppd = float(np.sum(loglike_pointwise))
    return -2.0 * (lppd - k_params)

fit_ok = True
try:
    # --- one regime: analytical Gaussian MLE baseline ---
    mu1 = float(y.mean())
    sig2_1 = float(np.var(y, ddof=0))
    k1 = 2
    ll1_point = -0.5 * np.log(2 * np.pi * sig2_1) - (y - mu1) ** 2 / (2 * sig2_1)
    waic1 = waic_from_pointwise(ll1_point, k1)

    # --- two regimes: switching mean and variance (2-state HMM) ---
    mod2 = sm.tsa.MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    res2 = mod2.fit(search_reps=20)
    p2 = np.asarray(res2.filtered_marginal_probabilities)
    if p2.shape[0] != len(y):
        p2 = p2.T
    mus2 = np.array([res2.params[0], res2.params[1]])
    sig2s2 = np.array([res2.params[-2], res2.params[-1]])
    dens2 = np.zeros(len(y))
    for _k in range(2):
        comp = np.exp(-0.5 * np.log(2 * np.pi * sig2s2[_k]) - (y - mus2[_k]) ** 2 / (2 * sig2s2[_k]))
        dens2 += p2[:, _k] * comp
    dens2 = np.clip(dens2, 1e-300, None)
    ll2_point = np.log(dens2)
    k2 = len(res2.params)
    waic2 = waic_from_pointwise(ll2_point, k2)

    smoothed = np.asarray(res2.smoothed_marginal_probabilities)
    if smoothed.ndim == 1:
        smoothed = smoothed.reshape(-1, 1)
    if smoothed.shape[0] == 2 and smoothed.shape[1] == len(y):
        smoothed = smoothed.T

    means = np.asarray([res2.params[i] for i in range(2)], dtype=float)
    high_regime = int(np.argmax(means))
    daily["p_high_regime"] = smoothed[:, high_regime]
except Exception as _e:
    print(type(_e).__name__, _e)
    import traceback; traceback.print_exc()
    fit_ok = False
    waic1, waic2 = np.nan, np.nan
    daily["p_high_regime"] = np.nan

delta_waic = waic2 - waic1
supported = bool(np.isfinite(delta_waic) and delta_waic <= -10)

daily["regime_label"] = np.where(daily["p_high_regime"] >= 0.5,
                                 "High-wait regime", "Low-wait regime")

# ---------------------------------------------------------------
# 3. Visualization
# ---------------------------------------------------------------
summary = pd.DataFrame({
    "metric": ["WAIC one-regime", "WAIC two-regime", "Delta WAIC (2 - 1)"],
    "value": [waic1, waic2, delta_waic],
    "order": [0, 1, 2],
})
summary["label"] = summary.apply(
    lambda r: f"{r['metric']}: {r['value']:.1f}" if np.isfinite(r["value"]) else f"{r['metric']}: n/a",
    axis=1)

verdict = ("SUPPORTED: Delta WAIC = {:.1f} <= -10 (two regimes strongly preferred)".format(delta_waic)
           if supported else
           "NOT SUPPORTED: Delta WAIC = {:.1f} > -10".format(delta_waic)
           if np.isfinite(delta_waic) else "Model did not converge")

base = alt.Chart(daily)

series = base.mark_line(color="#999999", strokeWidth=1).encode(
    x=alt.X("date:T", title="Submit date"),
    y=alt.Y("median_queue_wait:Q",
            scale=alt.Scale(type="log"),
            title="Daily MEDIAN(queue_wait), seconds (log scale)"),
)

pts = base.mark_point(filled=True, size=28).encode(
    x=alt.X("date:T", title="Submit date"),
    y=alt.Y("median_queue_wait:Q", scale=alt.Scale(type="log")),
    color=alt.Color("p_high_regime:Q",
                    scale=alt.Scale(scheme="redyellowblue", reverse=True, domain=[0, 1]),
                    title="P(high-wait regime)"),
    tooltip=[alt.Tooltip("date:T", title="Date"),
             alt.Tooltip("median_queue_wait:Q", title="Median wait (s)", format=".0f"),
             alt.Tooltip("n_jobs:Q", title="Jobs that day"),
             alt.Tooltip("p_high_regime:Q", title="P(high regime)", format=".2f"),
             alt.Tooltip("regime_label:N", title="Assigned regime")],
).properties(width=760, height=230,
             title="Daily median queue wait, shaded by 2-regime HMM state probability")

top = (series + pts)

prob_panel = base.mark_area(color="#d6604d", opacity=0.75, interpolate="step-after").encode(
    x=alt.X("date:T", title="Submit date"),
    y=alt.Y("p_high_regime:Q", title="P(high-wait regime)",
            scale=alt.Scale(domain=[0, 1])),
    tooltip=[alt.Tooltip("date:T", title="Date"),
             alt.Tooltip("p_high_regime:Q", title="P(high regime)", format=".2f")],
).properties(width=760, height=110,
             title="Smoothed regime probability (persistent 0/1 blocks = genuine two-regime behavior)")

half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
    color="black", strokeDash=[4, 4]).encode(y="y:Q")

prob_panel = prob_panel + half

# WAIC comparison panel
waic_df = summary[summary["metric"] != "Delta WAIC (2 - 1)"]
waic_bars = alt.Chart(waic_df).mark_bar(color="#4575b4").encode(
    x=alt.X("value:Q", title="WAIC (lower is better)",
            scale=alt.Scale(zero=False)),
    y=alt.Y("metric:N", sort=["WAIC one-regime", "WAIC two-regime"], title=None),
    tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("value:Q", format=".1f")],
).properties(width=380, height=80, title="Model comparison")

waic_text = alt.Chart(waic_df).mark_text(align="left", dx=4, color="black").encode(
    x=alt.X("value:Q"),
    y=alt.Y("metric:N", sort=["WAIC one-regime", "WAIC two-regime"]),
    text=alt.Text("value:Q", format=".1f"),
)

# Delta WAIC vs the -10 threshold
delta_df = pd.DataFrame({"label": ["Delta WAIC"], "value": [delta_waic]})
lo = float(min(-15.0, delta_waic - 5)) if np.isfinite(delta_waic) else -15.0
hi = float(max(5.0, delta_waic + 5)) if np.isfinite(delta_waic) else 5.0

delta_bar = alt.Chart(delta_df).mark_bar(
    color="#1a9850" if supported else "#b2182b").encode(
    x=alt.X("value:Q", title="Delta WAIC  =  WAIC(2-regime) - WAIC(1-regime)",
            scale=alt.Scale(domain=[lo, hi])),
    y=alt.Y("label:N", title=None),
    tooltip=[alt.Tooltip("value:Q", title="Delta WAIC", format=".2f")],
).properties(width=380, height=60,
             title="Hypothesis test: Delta WAIC <= -10 ?")

thresh = alt.Chart(pd.DataFrame({"x": [-10.0]})).mark_rule(
    color="black", strokeDash=[6, 4], size=2).encode(x="x:Q")

thresh_label = alt.Chart(pd.DataFrame({"x": [-10.0], "t": ["threshold = -10"]})).mark_text(
    align="left", dx=5, dy=-32, color="black").encode(x="x:Q", text="t:N")

delta_panel = delta_bar + thresh + thresh_label

verdict_text = alt.Chart(pd.DataFrame({"t": [verdict]})).mark_text(
    align="left", fontSize=13, fontWeight="bold",
    color="#1a9850" if supported else "#b2182b",
).encode(text="t:N").properties(width=760, height=24)

chart = alt.vconcat(
    top,
    prob_panel,
    alt.hconcat(waic_bars + waic_text, delta_panel),
    verdict_text,
).properties(
    title=alt.TitleParams(
        text="Is the daily median queue wait better described by TWO regimes than ONE?",
        subtitle="Markov-switching (HMM) fits to log daily MEDIAN(queue_wait); "
                 "hypothesis holds if WAIC(2-regime) - WAIC(1-regime) <= -10",
        anchor="start",
    )
).resolve_scale(color="independent")
