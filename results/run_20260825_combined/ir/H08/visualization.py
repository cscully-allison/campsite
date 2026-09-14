
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# Hypothesis:
#   @s.ci := confidence_interval(logistic_regression([partition, hour], [state_simple]))
#   @p.excludes_zero := (MIN(@s.ci) > 0) v (MAX(@s.ci) < 0)
#   (COUNT(@s.ci) WHERE @p.excludes_zero) >= 1
# i.e. at least one coefficient's 95% CI (log-odds scale) excludes zero.
# ---------------------------------------------------------------

# ---- Prepare modeling frame ----
cols = ["partition", "hour", "state_simple"]
d = df[cols].copy()
d["partition"] = d["partition"].astype(str)
d["state_simple"] = d["state_simple"].astype(str)
d["hour"] = pd.to_numeric(d["hour"], errors="coerce")
d = d.dropna(subset=["partition", "hour", "state_simple"])

# Subsample for tractability (deterministic)
MAX_N = 60000
if len(d) > MAX_N:
    d = d.sample(MAX_N, random_state=0)

# Binary outcome for logistic regression: job completed successfully vs not
d["y"] = (d["state_simple"] == "COMPLETED").astype(int)

# Keep the most common partitions so the design matrix is well conditioned
top_parts = d["partition"].value_counts().head(8).index.tolist()
d = d[d["partition"].isin(top_parts)].copy()

# Reference level = most frequent partition
ref = d["partition"].value_counts().idxmax()
levels = [ref] + [p for p in top_parts if p != ref and p in set(d["partition"])]
d["partition"] = pd.Categorical(d["partition"], categories=levels)

X = pd.get_dummies(d[["partition"]], columns=["partition"], drop_first=True, dtype=float)
X["hour"] = d["hour"].astype(float).values
X = sm.add_constant(X, has_constant="add")
y = d["y"].values

model = sm.Logit(y, X).fit(disp=0, maxiter=200)

ci = model.conf_int(alpha=0.05)
res = pd.DataFrame({
    "term": [str(t) for t in X.columns],
    "coef": model.params.values,
    "ci_low": np.asarray(ci)[:, 0],
    "ci_high": np.asarray(ci)[:, 1],
    "p_value": model.pvalues.values,
})

# Drop intercept (not a predictor effect)
res = res[res["term"] != "const"].reset_index(drop=True)

# Tidy term labels (safe field names / values)
res["term"] = (res["term"]
               .str.replace("partition_", "partition = ", regex=False)
               .str.replace("hour", "hour (per +1 h)", regex=False))

# @p.excludes_zero
res["excludes_zero"] = (res["ci_low"] > 0) | (res["ci_high"] < 0)
res["CI excludes zero"] = np.where(res["excludes_zero"], "Yes (significant)", "No")
res["odds_ratio"] = np.exp(res["coef"])
res["ci_low_or"] = np.exp(res["ci_low"])
res["ci_high_or"] = np.exp(res["ci_high"])

n_sig = int(res["excludes_zero"].sum())
verdict = ("HYPOTHESIS SUPPORTED: %d of %d coefficient CIs exclude 0 (>= 1)"
           % (n_sig, len(res))) if n_sig >= 1 else \
          ("HYPOTHESIS NOT SUPPORTED: 0 of %d coefficient CIs exclude 0" % len(res))
res["verdict"] = verdict

order = res.sort_values("coef")["term"].tolist()

base = alt.Chart(res)

rules = base.mark_rule(size=2.5).encode(
    x=alt.X("ci_low:Q", title="Logistic regression coefficient (log-odds of COMPLETED), 95% CI"),
    x2="ci_high:Q",
    y=alt.Y("term:N", sort=order, title="Predictor term"),
    color=alt.Color("CI excludes zero:N",
                    scale=alt.Scale(domain=["Yes (significant)", "No"],
                                    range=["#d62728", "#9e9e9e"]),
                    legend=alt.Legend(title="95% CI excludes 0?")),
    tooltip=["term:N", alt.Tooltip("coef:Q", format=".4f"),
             alt.Tooltip("ci_low:Q", format=".4f"),
             alt.Tooltip("ci_high:Q", format=".4f"),
             alt.Tooltip("odds_ratio:Q", format=".3f"),
             alt.Tooltip("p_value:Q", format=".3g"),
             "CI excludes zero:N"],
)

pts = base.mark_point(filled=True, size=90).encode(
    x="coef:Q",
    y=alt.Y("term:N", sort=order),
    color=alt.Color("CI excludes zero:N",
                    scale=alt.Scale(domain=["Yes (significant)", "No"],
                                    range=["#d62728", "#9e9e9e"]),
                    legend=None),
    tooltip=["term:N", alt.Tooltip("coef:Q", format=".4f"),
             alt.Tooltip("ci_low:Q", format=".4f"),
             alt.Tooltip("ci_high:Q", format=".4f"),
             alt.Tooltip("p_value:Q", format=".3g")],
)

zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(
    color="black", strokeDash=[5, 4], size=1.5
).encode(x="z:Q")

labels = base.mark_text(align="left", dx=8, fontSize=10).encode(
    x="ci_high:Q",
    y=alt.Y("term:N", sort=order),
    text=alt.Text("odds_ratio:Q", format=".2f"),
)

chart = (rules + pts + zero + labels).properties(
    width=560,
    height=alt.Step(24),
    title=alt.TitleParams(
        text="Do any logistic_regression([partition, hour] -> state_simple) coefficient CIs exclude zero?",
        subtitle=[verdict,
                  "Outcome: P(state_simple = COMPLETED); reference partition = %s; n = %d" % (ref, len(d)),
                  "Text labels show odds ratios (exp(coef))."],
        anchor="start", fontSize=13, subtitleFontSize=11
    )
)
