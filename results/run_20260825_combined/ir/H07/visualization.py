import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Build per-partition NODE_FAIL rate -------------------------------------
d = df[["partition", "state_simple", "id"]].copy()
d["partition"] = d["partition"].astype(str)
d["state_simple"] = d["state_simple"].astype(str)
d["is_node_fail"] = (d["state_simple"] == "NODE_FAIL").astype(float)

grp = d.groupby("partition", dropna=False).agg(
    n_jobs=("id", "count"),
    n_node_fail=("is_node_fail", "sum"),
)
grp = grp.reset_index()
grp["node_fail_rate"] = grp["n_node_fail"] / grp["n_jobs"]

# ---- Hypothesis filter: partitions with small job counts (COUNT(id) <= 5) ----
# The filter threshold is ambiguous in the hypothesis; treat it as small-sample
# exclusion. Keep partitions with more than 5 jobs as the "analysis set".
SMALL_N = 5
grp["group_label"] = np.where(
    grp["n_jobs"] <= SMALL_N, "COUNT(id) <= 5 (excluded)", "COUNT(id) > 5 (analysis set)"
)

analysis = grp[grp["n_jobs"] > SMALL_N].copy()

# ---- Variability of the rate across partitions ------------------------------
rates = analysis["node_fail_rate"].to_numpy(dtype=float)
sd = float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0
mean_rate = float(np.mean(rates)) if len(rates) > 0 else 0.0

# Bootstrap CI for the standard deviation (is STDDEV > 0 meaningfully?)
rng = np.random.default_rng(0)
if len(rates) > 1:
    boot = np.array([
        np.std(rng.choice(rates, size=len(rates), replace=True), ddof=1)
        for _ in range(2000)
    ])
    lo, hi = np.percentile(boot, [2.5, 97.5])
else:
    lo, hi = 0.0, 0.0

# Pooled-rate reference: if all partitions shared one true rate, the expected
# spread would come from binomial noise alone.
pooled = analysis["n_node_fail"].sum() / analysis["n_jobs"].sum() if len(analysis) else 0.0
expected_binomial_sd = (
    float(np.sqrt(np.mean(pooled * (1 - pooled) / analysis["n_jobs"].to_numpy(dtype=float))))
    if len(analysis) else 0.0
)

plot_df = grp.sort_values("node_fail_rate", ascending=False).copy()
plot_df["node_fail_rate_pct"] = plot_df["node_fail_rate"] * 100.0
plot_df["mean_rate_pct"] = mean_rate * 100.0

summary_text = (
    f"Across {len(analysis)} partitions (n>{SMALL_N}):  "
    f"STDDEV(node_fail_rate) = {sd*100:.3f}%  "
    f"[bootstrap 95% CI {lo*100:.3f}%, {hi*100:.3f}%];  "
    f"mean = {mean_rate*100:.3f}%;  "
    f"spread expected from binomial noise alone = {expected_binomial_sd*100:.3f}%"
)

order = plot_df["partition"].tolist()

bars = (
    alt.Chart(plot_df)
    .mark_bar()
    .encode(
        x=alt.X("node_fail_rate_pct:Q", title="NODE_FAIL rate (% of jobs in partition)"),
        y=alt.Y("partition:N", sort=order, title="Partition"),
        color=alt.Color(
            "group_label:N",
            title="Sample size filter",
            scale=alt.Scale(
                domain=["COUNT(id) > 5 (analysis set)", "COUNT(id) <= 5 (excluded)"],
                range=["#4c78a8", "#cccccc"],
            ),
        ),
        opacity=alt.Opacity(
            "group_label:N",
            scale=alt.Scale(
                domain=["COUNT(id) > 5 (analysis set)", "COUNT(id) <= 5 (excluded)"],
                range=[1.0, 0.45],
            ),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("partition:N", title="Partition"),
            alt.Tooltip("n_jobs:Q", title="Jobs (COUNT(id))", format=","),
            alt.Tooltip("n_node_fail:Q", title="NODE_FAIL jobs", format=","),
            alt.Tooltip("node_fail_rate_pct:Q", title="NODE_FAIL rate (%)", format=".4f"),
            alt.Tooltip("group_label:N", title="Filter"),
        ],
    )
)

mean_rule = (
    alt.Chart(pd.DataFrame({"mean_rate_pct": [mean_rate * 100.0]}))
    .mark_rule(color="firebrick", strokeDash=[6, 4], size=2)
    .encode(
        x="mean_rate_pct:Q",
        tooltip=[alt.Tooltip("mean_rate_pct:Q", title="Mean rate across partitions (%)", format=".4f")],
    )
)

band = (
    alt.Chart(
        pd.DataFrame({
            "lo": [max(0.0, (mean_rate - sd) * 100.0)],
            "hi": [(mean_rate + sd) * 100.0],
        })
    )
    .mark_rect(color="firebrick", opacity=0.10)
    .encode(x="lo:Q", x2="hi:Q")
)

chart = (
    (band + bars + mean_rule)
    .properties(
        width=560,
        height=max(300, 16 * len(plot_df)),
        title=alt.TitleParams(
            text="NODE_FAIL rate varies across partitions",
            subtitle=[
                summary_text,
                "Red dashed line = mean rate; shaded band = mean +/- 1 STDDEV across partitions.",
                "Hypothesis STDDEV(node_fail_rate) > 0 holds if the band has non-zero width and bars differ.",
            ],
            anchor="start",
        ),
    )
    .resolve_scale(x="shared")
)
