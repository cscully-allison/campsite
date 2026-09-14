
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.proportion import proportion_confint

alt.data_transformers.disable_max_rows()

n_total = len(df)

counts = (
    df["user_hash"]
    .astype("string")
    .value_counts()
    .rename_axis("user_hash")
    .reset_index(name="n_records")
)
counts["share"] = counts["n_records"] / n_total
counts["rank"] = np.arange(1, len(counts) + 1)

top = counts.head(15).copy()

# Wilson confidence intervals for each user's share of all records
lo, hi = proportion_confint(top["n_records"], n_total, alpha=0.05, method="wilson")
top["ci_low"] = lo
top["ci_high"] = hi

target = "24b498e"
top["is_target"] = np.where(top["user_hash"] == target, "24b498e", "other users")
top["label"] = top["share"].map(lambda v: f"{v*100:.2f}%")

# stats for the hypothesized user (may not be the most frequent)
tgt_row = counts[counts["user_hash"] == target]
tgt_share = float(tgt_row["share"].iloc[0]) if len(tgt_row) else float("nan")
tgt_rank = int(tgt_row["rank"].iloc[0]) if len(tgt_row) else -1
top_user = counts.iloc[0]["user_hash"]
top_share = float(counts.iloc[0]["share"])

base = alt.Chart(top)

bars = base.mark_bar().encode(
    x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Share of all records"),
    y=alt.Y("user_hash:N", sort="-x", title="user_hash"),
    color=alt.Color("is_target:N", title="",
                    scale=alt.Scale(domain=["24b498e", "other users"],
                                    range=["#d62728", "#9ecae1"])),
    tooltip=[alt.Tooltip("user_hash:N"),
             alt.Tooltip("rank:Q", title="frequency rank"),
             alt.Tooltip("n_records:Q", format=","),
             alt.Tooltip("share:Q", format=".3%"),
             alt.Tooltip("ci_low:Q", format=".3%", title="95% CI low"),
             alt.Tooltip("ci_high:Q", format=".3%", title="95% CI high")],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    x="ci_low:Q", x2="ci_high:Q", y=alt.Y("user_hash:N", sort="-x")
)

labels = base.mark_text(align="left", dx=4, fontSize=10).encode(
    x="share:Q", y=alt.Y("user_hash:N", sort="-x"), text="label:N"
)

thresh_df = pd.DataFrame({"t": [0.15], "lbl": ["15% threshold"]})
thresh = alt.Chart(thresh_df).mark_rule(color="black", strokeDash=[6, 4]).encode(x="t:Q")
thresh_txt = alt.Chart(thresh_df).mark_text(
    align="left", dx=5, dy=-8, color="black", fontSize=11
).encode(x="t:Q", y=alt.value(5), text="lbl:N")

chart = (bars + ci + labels + thresh + thresh_txt).properties(
    width=520, height=420,
    title=alt.TitleParams(
        text="Is user_hash 24b498e the most frequent user, with >15% of all records?",
        subtitle=[
            f"Total records: {n_total:,}. 15% threshold = {0.15*n_total:,.0f} records.",
            f"24b498e: {tgt_share*100:.2f}% of records (rank {tgt_rank} of {len(counts)} users).",
            f"Most frequent user is {top_user} with {top_share*100:.2f}%.",
            "Black rules = 95% Wilson CI for each user's share.",
        ],
    ),
)
