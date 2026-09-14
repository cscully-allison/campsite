
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# Hypothesis:
#   Robust regression of cpu_used on processors_req, restricted to
#   COMPLETED jobs.  The claim is that the slope (expectation of the
#   robust regression coefficient) is < 1, and that the upper end of
#   its confidence interval is also < 1.
# ---------------------------------------------------------------

# --- 1. Prepare the analysis sample -----------------------------
cols = ["state_simple", "processors_req", "cpu_used"]
d = df[cols].copy()
d["state_simple"] = d["state_simple"].astype(str)
d["processors_req"] = pd.to_numeric(d["processors_req"], errors="coerce")
d["cpu_used"] = pd.to_numeric(d["cpu_used"], errors="coerce")

d = d[(d["state_simple"] == "COMPLETED")].dropna(subset=["processors_req", "cpu_used"])
d = d[np.isfinite(d["processors_req"]) & np.isfinite(d["cpu_used"])]

# Subsample for tractability (deterministic)
MAX_N = 60000
if len(d) > MAX_N:
    d = d.sample(MAX_N, random_state=0)

# --- 2. Robust regression (Huber M-estimator) -------------------
X = sm.add_constant(d[["processors_req"]].astype(float), has_constant="add")
y = d["cpu_used"].astype(float).values
rlm_res = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()

slope = float(rlm_res.params["processors_req"])
intercept = float(rlm_res.params["const"])
ci = rlm_res.conf_int(alpha=0.05)
ci_low = float(ci.loc["processors_req", 0])
ci_high = float(ci.loc["processors_req", 1])

# --- 3. Panel A: data + fitted robust line vs. the slope = 1 reference
# Bin the raw scatter so the chart stays light-weight
plot_df = d.sample(min(len(d), 5000), random_state=1).rename(
    columns={"processors_req": "processors req", "cpu_used": "cpu used"}
)

x_min = float(d["processors_req"].min())
x_max = float(d["processors_req"].max())
line_df = pd.DataFrame({"processors req": [x_min, x_max]})
line_df["robust fit"] = intercept + slope * line_df["processors req"]
line_df["slope equals 1 reference"] = intercept + 1.0 * line_df["processors req"]
line_long = line_df.melt(
    id_vars="processors req", var_name="series", value_name="cpu used"
)

points = (
    alt.Chart(plot_df)
    .mark_point(opacity=0.15, size=12, color="#888888", filled=True)
    .encode(
        x=alt.X("processors req:Q", title="processors_req (COMPLETED jobs)"),
        y=alt.Y("cpu used:Q", title="cpu_used", scale=alt.Scale(type="symlog")),
        tooltip=["processors req:Q", "cpu used:Q"],
    )
)

fits = (
    alt.Chart(line_long)
    .mark_line(size=2.5)
    .encode(
        x="processors req:Q",
        y=alt.Y("cpu used:Q", scale=alt.Scale(type="symlog")),
        color=alt.Color(
            "series:N",
            title="Line",
            scale=alt.Scale(
                domain=["robust fit", "slope equals 1 reference"],
                range=["#1f77b4", "#d62728"],
            ),
        ),
        detail="series:N",
        tooltip=["series:N", "cpu used:Q"],
    )
)

panel_a = (points + fits).properties(
    width=380, height=300, title="Robust regression: cpu_used ~ processors_req"
)

# --- 4. Panel B: slope estimate with 95% CI vs. threshold of 1 ---
est_df = pd.DataFrame(
    {
        "term": ["robust slope (processors_req)"],
        "estimate": [slope],
        "ci lower": [ci_low],
        "ci upper": [ci_high],
        "threshold": [1.0],
        "supports hypothesis": [
            "supported (CI upper < 1)" if ci_high < 1.0 else "not supported (CI upper >= 1)"
        ],
        "n jobs": [int(len(d))],
    }
)

err = (
    alt.Chart(est_df)
    .mark_rule(size=3)
    .encode(
        y=alt.Y("term:N", title=None),
        x=alt.X(
            "ci lower:Q",
            title="Robust slope estimate (cpu_used per processor requested)",
            scale=alt.Scale(zero=False),
        ),
        x2="ci upper:Q",
        color=alt.Color(
            "supports hypothesis:N",
            title="Verdict",
            scale=alt.Scale(
                domain=[
                    "supported (CI upper < 1)",
                    "not supported (CI upper >= 1)",
                ],
                range=["#2ca02c", "#d62728"],
            ),
        ),
        tooltip=[
            "estimate:Q",
            "ci lower:Q",
            "ci upper:Q",
            "supports hypothesis:N",
            "n jobs:Q",
        ],
    )
)

pt = (
    alt.Chart(est_df)
    .mark_point(size=110, filled=True)
    .encode(
        y=alt.Y("term:N", title=None),
        x=alt.X("estimate:Q"),
        color=alt.Color(
            "supports hypothesis:N",
            scale=alt.Scale(
                domain=[
                    "supported (CI upper < 1)",
                    "not supported (CI upper >= 1)",
                ],
                range=["#2ca02c", "#d62728"],
            ),
        ),
        tooltip=[
            "estimate:Q",
            "ci lower:Q",
            "ci upper:Q",
            "supports hypothesis:N",
        ],
    )
)

thresh = (
    alt.Chart(est_df)
    .mark_rule(strokeDash=[6, 4], color="black", size=2)
    .encode(x="threshold:Q")
)

label = (
    alt.Chart(est_df)
    .mark_text(align="left", dx=8, dy=-18, fontSize=11)
    .encode(
        y=alt.Y("term:N", title=None),
        x=alt.X("ci upper:Q"),
        text="supports hypothesis:N",
    )
)

panel_b = (err + pt + thresh + label).properties(
    width=380,
    height=120,
    title="95% CI for robust slope vs. threshold = 1 (dashed)",
)

chart = alt.vconcat(panel_a, panel_b).resolve_scale(color="independent").properties(
    title="Is the robust cpu_used~processors_req slope (and its CI upper bound) below 1? (COMPLETED jobs)"
)
