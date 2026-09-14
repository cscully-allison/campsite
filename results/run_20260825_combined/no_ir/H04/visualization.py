
import numpy as np
import pandas as pd
import altair as alt

# ---- Data prep -------------------------------------------------------------
d = df[["ALLOCATION_AWARD_CATEGORY", "EXIT_CODE"]].copy()
d["fail"] = (d["EXIT_CODE"] != 0).astype(int)

agg = (
    d.groupby("ALLOCATION_AWARD_CATEGORY")
     .agg(failures=("fail", "sum"), n=("fail", "size"))
     .reset_index()
)
agg = agg[agg["n"] >= 5]  # keep categories with enough data

# ---- Bayesian binomial model: Beta(1,1) prior -> Beta(1+y, 1+n-y) posterior --
rng = np.random.default_rng(0)
NDRAW = 20000
draws = {
    row.ALLOCATION_AWARD_CATEGORY: rng.beta(1 + row.failures, 1 + row.n - row.failures, NDRAW)
    for row in agg.itertuples()
}

base_cat = "Discretionary"
base_draws = draws[base_cat]

rows = []
any_exceed = np.zeros(NDRAW, dtype=bool)
for cat, dr in draws.items():
    if cat == base_cat:
        continue
    diff = (dr - base_draws) * 100.0  # percentage points
    p_gt2 = float(np.mean(np.abs(diff) >= 2.0))
    any_exceed |= (np.abs(diff) >= 2.0)
    rows.append({
        "Category": cat,
        "Posterior mean diff pp": float(np.mean(diff)),
        "Lower 95": float(np.percentile(diff, 2.5)),
        "Upper 95": float(np.percentile(diff, 97.5)),
        "Prob abs diff ge 2pp": p_gt2,
        "n": int(agg.loc[agg["ALLOCATION_AWARD_CATEGORY"] == cat, "n"].iloc[0]),
    })

post = pd.DataFrame(rows).sort_values("Posterior mean diff pp")
p_any = float(np.mean(any_exceed))
post["Label"] = post.apply(
    lambda r: f"P(|diff|>=2pp) = {r['Prob abs diff ge 2pp']:.3f}  (n={r['n']:,})", axis=1
)

# ---- Visualization ---------------------------------------------------------
y_enc = alt.Y("Category:N", sort=list(post["Category"]), title="Allocation award category")

interval = alt.Chart(post).mark_rule(size=3, color="#4c78a8").encode(
    y=y_enc,
    x=alt.X("Lower 95:Q", title="Posterior difference in failure rate vs Discretionary (percentage points)"),
    x2="Upper 95:Q",
    tooltip=["Category", "Posterior mean diff pp", "Lower 95", "Upper 95",
             "Prob abs diff ge 2pp", "n"],
)

pts = alt.Chart(post).mark_point(size=110, filled=True, color="#4c78a8").encode(
    y=y_enc, x="Posterior mean diff pp:Q",
    tooltip=["Category", "Posterior mean diff pp", "Prob abs diff ge 2pp", "n"],
)

zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(
    color="black", strokeDash=[4, 4]).encode(x="v:Q")

rope = alt.Chart(pd.DataFrame({"v": [-2.0, 2.0]})).mark_rule(
    color="red", strokeDash=[2, 3]).encode(x="v:Q")

labels = alt.Chart(post).mark_text(align="left", dx=8, fontSize=10).encode(
    y=y_enc,
    x=alt.X("Upper 95:Q"),
    text="Label:N",
)

chart = (interval + pts + zero + rope + labels).properties(
    width=560, height=180,
    title={
        "text": "Bayesian binomial model: job failure rate (EXIT_CODE != 0) vs Discretionary",
        "subtitle": [
            "Beta(1,1)-Binomial posteriors; points = posterior mean difference, bars = 95% credible interval.",
            "Red dashed lines mark the +/-2 percentage-point threshold.",
            f"Posterior P(at least one category differs from Discretionary by >= 2 pp) = {p_any:.3f} "
            f"-> hypothesis {'SUPPORTED' if p_any > 0.80 else 'NOT SUPPORTED'} (threshold 0.80)",
        ],
    },
)
