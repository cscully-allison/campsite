
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# @e.rate := COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*) per award category
# ---------------------------------------------------------------
d = df[["ALLOCATION_AWARD_CATEGORY", "EXIT_CODE"]].dropna().copy()
d["FAILED"] = (d["EXIT_CODE"] != 0).astype(int)

agg = (
    d.groupby("ALLOCATION_AWARD_CATEGORY")
     .agg(failures=("FAILED", "sum"), n=("FAILED", "size"))
     .reset_index()
)
agg = agg[agg["n"] >= 30].copy()
agg["rate"] = agg["failures"] / agg["n"]

BASE = "Discretionary"
base_row = agg[agg["ALLOCATION_AWARD_CATEGORY"] == BASE]
base_rate = float(base_row["rate"].iloc[0]) if len(base_row) else float(agg["rate"].mean())
base_f = int(base_row["failures"].iloc[0]) if len(base_row) else 0
base_n = int(base_row["n"].iloc[0]) if len(base_row) else 0

# ---------------------------------------------------------------
# Bayesian binomial model: Beta(1,1) conjugate posterior for each
# category's failure rate; posterior probability that the gap versus
# Discretionary is >= 0.02 (Monte-Carlo from the posteriors).
# ---------------------------------------------------------------
rng = np.random.default_rng(0)
NS = 40000
base_draws = rng.beta(base_f + 1, base_n - base_f + 1, NS)

rows = []
for _, r in agg.iterrows():
    cat = r["ALLOCATION_AWARD_CATEGORY"]
    f, n = int(r["failures"]), int(r["n"])
    draws = rng.beta(f + 1, n - f + 1, NS)
    gap_draws = draws - base_draws
    # Wilson interval on the raw rate (statsmodels) for the observed-rate display
    lo, hi = sm.stats.proportion_confint(f, n, alpha=0.05, method="wilson")
    rows.append({
        "Category": cat,
        "n_jobs": n,
        "failures": f,
        "rate": f / n,
        "ci_low": lo,
        "ci_high": hi,
        "gap": f / n - base_rate,
        "post_prob_gap_ge_002": float((gap_draws >= 0.02).mean()),
        "gap_post_mean": float(gap_draws.mean()),
        "gap_ci_low": float(np.quantile(gap_draws, 0.025)),
        "gap_ci_high": float(np.quantile(gap_draws, 0.975)),
    })

res = pd.DataFrame(rows).sort_values("rate", ascending=False)
res["Supports hypothesis"] = np.where(
    res["Category"] == BASE, "Reference (Discretionary)",
    np.where(res["post_prob_gap_ge_002"] > 0.80, "Yes  P>0.80", "No  P<=0.80")
)
res["prob_label"] = res["post_prob_gap_ge_002"].map(lambda v: f"{v:.3f}")

order = res["Category"].tolist()
color_scale = alt.Scale(
    domain=["Yes  P>0.80", "No  P<=0.80", "Reference (Discretionary)"],
    range=["#1a9850", "#d73027", "#8c8c8c"],
)

tips = [
    alt.Tooltip("Category:N"),
    alt.Tooltip("n_jobs:Q", format=","),
    alt.Tooltip("rate:Q", title="failure rate", format=".4f"),
    alt.Tooltip("gap:Q", title="gap vs Discretionary", format=".4f"),
    alt.Tooltip("gap_ci_low:Q", title="gap 95% low", format=".4f"),
    alt.Tooltip("gap_ci_high:Q", title="gap 95% high", format=".4f"),
    alt.Tooltip("post_prob_gap_ge_002:Q", title="P(gap >= 0.02)", format=".3f"),
]

# Left panel: observed non-zero-exit rate per award category (Wilson 95% CI)
bars = alt.Chart(res).mark_bar().encode(
    y=alt.Y("Category:N", sort=order, title="Allocation award category"),
    x=alt.X("rate:Q", title="Non-zero EXIT_CODE rate", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Supports hypothesis:N", scale=color_scale,
                    legend=alt.Legend(title="Posterior decision")),
    tooltip=tips,
)
err = alt.Chart(res).mark_rule(color="black").encode(
    y=alt.Y("Category:N", sort=order), x="ci_low:Q", x2="ci_high:Q"
)
base_rule = alt.Chart(pd.DataFrame({"v": [base_rate], "lab": ["Discretionary rate"]})).mark_rule(
    color="black", strokeDash=[4, 3]
).encode(x="v:Q")
thresh_rule = alt.Chart(pd.DataFrame({"v": [base_rate + 0.02]})).mark_rule(
    color="#333", strokeDash=[1, 2]
).encode(x="v:Q")

left = (bars + err + base_rule + thresh_rule).properties(
    width=320, height=200, title="Observed failure rate by award category (95% Wilson CI)"
)

# Right panel: posterior probability that gap vs Discretionary >= 0.02
prob = alt.Chart(res).mark_bar().encode(
    y=alt.Y("Category:N", sort=order, title=None, axis=alt.Axis(labels=False)),
    x=alt.X("post_prob_gap_ge_002:Q", title="P(rate - Discretionary rate >= 0.02 | data)",
            scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Supports hypothesis:N", scale=color_scale, legend=None),
    tooltip=tips,
)
thr = alt.Chart(pd.DataFrame({"t": [0.80]})).mark_rule(color="black", strokeDash=[5, 3]).encode(x="t:Q")
labels = alt.Chart(res).mark_text(align="left", dx=4, fontSize=10).encode(
    y=alt.Y("Category:N", sort=order),
    x=alt.X("post_prob_gap_ge_002:Q"),
    text="prob_label:N",
)

right = (prob + thr + labels).properties(
    width=320, height=200,
    title="Bayesian binomial posterior probability (threshold 0.80)"
)

chart = alt.hconcat(left, right).properties(
    title="Does any allocation award category exceed Discretionary's job-failure rate by >= 2 points with posterior probability > 0.80?"
).resolve_scale(color="shared")
