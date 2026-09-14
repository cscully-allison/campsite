
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.proportion import proportion_confint

alt.data_transformers.disable_max_rows()

TARGET = "24b498e"
THRESHOLD = 0.15

users = df["user_hash"].astype(str)
n_total = int(len(users))

counts = users.value_counts()

# Top 10 users by job count, ensuring the target user is included
top_users = list(counts.head(10).index)
if TARGET not in top_users:
    top_users.append(TARGET)

rows = []
for u in top_users:
    k = int(counts.get(u, 0))
    lo, hi = proportion_confint(k, n_total, alpha=0.05, method="normal")
    rows.append({
        "user_hash": u,
        "job_count": k,
        "proportion": k / n_total if n_total else np.nan,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "is_target": "Target user (24b498e)" if u == TARGET else "Other users",
    })

prop_df = pd.DataFrame(rows).sort_values("proportion", ascending=False).reset_index(drop=True)
prop_df["pct_label"] = (prop_df["proportion"] * 100).round(2).astype(str) + "%"

order = prop_df["user_hash"].tolist()

base = alt.Chart(prop_df)

bars = base.mark_bar().encode(
    y=alt.Y("user_hash:N", sort=order, title="User hash"),
    x=alt.X("proportion:Q", title="Share of all jobs", axis=alt.Axis(format="%")),
    color=alt.Color(
        "is_target:N",
        title="",
        scale=alt.Scale(
            domain=["Target user (24b498e)", "Other users"],
            range=["#d62728", "#aec7e8"],
        ),
    ),
    tooltip=[
        alt.Tooltip("user_hash:N", title="User"),
        alt.Tooltip("job_count:Q", title="Jobs", format=","),
        alt.Tooltip("proportion:Q", title="Share", format=".3%"),
        alt.Tooltip("ci_low:Q", title="95% CI low", format=".3%"),
        alt.Tooltip("ci_high:Q", title="95% CI high", format=".3%"),
    ],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    y=alt.Y("user_hash:N", sort=order),
    x="ci_low:Q",
    x2="ci_high:Q",
)

labels = base.mark_text(align="left", dx=4, fontSize=11).encode(
    y=alt.Y("user_hash:N", sort=order),
    x=alt.X("proportion:Q"),
    text="pct_label:N",
)

thresh_df = pd.DataFrame({"threshold": [THRESHOLD], "label": ["Hypothesized threshold = 15%"]})

thresh_rule = alt.Chart(thresh_df).mark_rule(
    color="black", strokeDash=[6, 4], strokeWidth=2
).encode(x=alt.X("threshold:Q"))

thresh_text = alt.Chart(thresh_df).mark_text(
    align="left", dx=5, dy=-8, color="black", fontSize=11
).encode(x=alt.X("threshold:Q"), y=alt.value(0), text="label:N")

chart = (bars + ci + labels + thresh_rule + thresh_text).properties(
    width=560,
    height=320,
    title=alt.TitleParams(
        text="Does user 24b498e account for more than 15% of all jobs?",
        subtitle=[
            f"Total jobs = {n_total:,}; user 24b498e jobs = {int(counts.get(TARGET, 0)):,} "
            f"({counts.get(TARGET, 0) / n_total:.2%})",
            "Black rules show 95% binomial confidence intervals; dashed line marks the 0.15 threshold.",
        ],
    ),
)
