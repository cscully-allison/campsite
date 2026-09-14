
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# 0. Work on a manageable sample (dataset can be ~10M rows)
# ---------------------------------------------------------------
work = df[["HOST", "GPU_TEMPERATURE_AVG"]].dropna()
MAX_N = 300000
if len(work) > MAX_N:
    work = work.sample(MAX_N, random_state=0)
work = work.reset_index(drop=True)

# ---------------------------------------------------------------
# 1. Outcome: @p.hot := GPU_TEMPERATURE_AVG >= 54.25
# ---------------------------------------------------------------
THRESH = 54.25
work["hot"] = (work["GPU_TEMPERATURE_AVG"] >= THRESH).astype(int)

# ---------------------------------------------------------------
# 2. logistic_regression([HOST], [hot]) -> predictions
#    HOST is a 560-level categorical; use a one-hot design matrix.
#    Keep hosts with enough samples so the fit is stable.
# ---------------------------------------------------------------
counts = work["HOST"].value_counts()
keep_hosts = counts[counts >= 30].index
work = work[work["HOST"].isin(keep_hosts)].reset_index(drop=True)

X = pd.get_dummies(work["HOST"], prefix="H", drop_first=True).astype(float)
X = sm.add_constant(X, has_constant="add")
y = work["hot"].values

try:
    model = sm.Logit(y, X).fit(disp=0, method="lbfgs", maxiter=200)
    work["pred_prob"] = np.asarray(model.predict(X))
except Exception:
    # Fallback: separation-safe regularized fit
    model = sm.Logit(y, X).fit_regularized(disp=0, alpha=1e-4, maxiter=200)
    work["pred_prob"] = np.asarray(model.predict(X))

# ---------------------------------------------------------------
# 3. Restrict to the hot subset (WHERE @p.hot) for the aggregates
# ---------------------------------------------------------------
hot = work[work["hot"] == 1]

# @e.host_prob := MEDIAN(pred) BY EACH(HOST) WHERE hot
host_prob = (
    hot.groupby("HOST", as_index=False)["pred_prob"]
    .agg(host_median_prob="median", n_hot_samples="size")
)

# @e.max_host_prob := MAX(@e.host_prob)
max_host_prob = float(host_prob["host_median_prob"].max())
max_host = host_prob.loc[host_prob["host_median_prob"].idxmax(), "HOST"]

# @e.fleet_prob := AVG(pred) WHERE hot
fleet_prob = float(hot["pred_prob"].mean())

gap = max_host_prob - fleet_prob
supported = gap >= 0.10
threshold_line = fleet_prob + 0.10

# ---------------------------------------------------------------
# 4. Prepare plotting frames
# ---------------------------------------------------------------
host_prob = host_prob.sort_values("host_median_prob", ascending=False).reset_index(drop=True)
host_prob["rank"] = np.arange(1, len(host_prob) + 1)
host_prob["is_max_host"] = np.where(host_prob["HOST"] == max_host, "Max host", "Other hosts")

band = pd.DataFrame({"lo": [min(fleet_prob, max_host_prob)],
                     "hi": [max(fleet_prob, max_host_prob)]})

rules = pd.DataFrame({
    "value": [fleet_prob, threshold_line],
    "label": ["Fleet AVG predicted P(hot) = %.3f" % fleet_prob,
              "Required: fleet AVG + 0.10 = %.3f" % threshold_line],
})

verdict = pd.DataFrame({
    "x": [len(host_prob) * 0.5],
    "y": [max(max_host_prob, threshold_line) + 0.04],
    "label": ["max host median (%s) = %.3f   |   fleet avg = %.3f   |   gap = %.3f   ->  %s"
              % (max_host, max_host_prob, fleet_prob, gap,
                 "SUPPORTED (gap >= 0.10)" if supported else "NOT SUPPORTED (gap < 0.10)")],
})

# ---------------------------------------------------------------
# 5. Chart
# ---------------------------------------------------------------
base_x = alt.X("rank:Q", title="Hosts ranked by median predicted P(hot)  (hot samples only)")

gap_band = alt.Chart(band).mark_rect(opacity=0.15, color="#e45756").encode(
    y=alt.Y("lo:Q", title="Predicted probability of hot (GPU_TEMPERATURE_AVG >= 54.25)",
            scale=alt.Scale(zero=False)),
    y2="hi:Q",
)

pts = alt.Chart(host_prob).mark_point(filled=True).encode(
    x=base_x,
    y=alt.Y("host_median_prob:Q", scale=alt.Scale(zero=False)),
    color=alt.Color("is_max_host:N", title="",
                    scale=alt.Scale(domain=["Max host", "Other hosts"],
                                    range=["#e45756", "#4c78a8"])),
    size=alt.Size("is_max_host:N", legend=None,
                  scale=alt.Scale(domain=["Max host", "Other hosts"], range=[160, 25])),
    opacity=alt.Opacity("is_max_host:N", legend=None,
                        scale=alt.Scale(domain=["Max host", "Other hosts"], range=[1.0, 0.55])),
    tooltip=[alt.Tooltip("HOST:N"),
             alt.Tooltip("host_median_prob:Q", format=".4f", title="median predicted P(hot)"),
             alt.Tooltip("n_hot_samples:Q", title="hot samples"),
             alt.Tooltip("rank:Q")],
)

fleet_rule = alt.Chart(rules).mark_rule(strokeDash=[6, 4], size=2).encode(
    y=alt.Y("value:Q", scale=alt.Scale(zero=False)),
    color=alt.Color("label:N", title="Reference lines",
                    scale=alt.Scale(range=["#54a24b", "#000000"])),
    tooltip=[alt.Tooltip("label:N"), alt.Tooltip("value:Q", format=".4f")],
)

verdict_text = alt.Chart(verdict).mark_text(align="center", fontSize=12, fontWeight="bold").encode(
    x=alt.X("x:Q"),
    y=alt.Y("y:Q", scale=alt.Scale(zero=False)),
    text="label:N",
)

chart = (gap_band + pts + fleet_rule + verdict_text).properties(
    width=760, height=420,
    title="Does the hottest host's median predicted P(hot) exceed the fleet average by >= 0.10?"
).resolve_scale(color="independent")
