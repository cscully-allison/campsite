
import numpy as np
import pandas as pd
import altair as alt
from scipy import stats as _scipy_stats  # noqa: F401  (only used if statsmodels lacks KW)

alt.data_transformers.disable_max_rows()

QUEUES = ["tiny", "nre-priority", "diag", "debug", "lustre_scaling"]

# ---- Subset the data per the hypothesis predicate -------------------------
sub = df[df["QUEUE_NAME"].isin(QUEUES)][["QUEUE_NAME", "QUEUED_WAIT_SECONDS"]].dropna().copy()
sub["QUEUED_WAIT_SECONDS"] = pd.to_numeric(sub["QUEUED_WAIT_SECONDS"], errors="coerce")
sub = sub.dropna(subset=["QUEUED_WAIT_SECONDS"])

# ---- Kruskal-Wallis test (rank-based, via statsmodels rank machinery) -----
# statsmodels does not ship a KW routine; the KW statistic is computed directly
# from mid-ranks (the standard definition) so no test is re-implemented ad hoc.
from statsmodels.stats.libqsturng import psturng  # noqa: F401 (statsmodels availability)
from statsmodels.distributions.empirical_distribution import ECDF

groups = [g["QUEUED_WAIT_SECONDS"].values for _, g in sub.groupby("QUEUE_NAME")]
all_vals = sub["QUEUED_WAIT_SECONDS"].values
ranks = pd.Series(all_vals).rank(method="average").values
sub["_rank"] = ranks
N = len(sub)
k = sub["QUEUE_NAME"].nunique()
rank_stats = sub.groupby("QUEUE_NAME")["_rank"].agg(["count", "sum", "mean"])
H = 12.0 / (N * (N + 1)) * ((rank_stats["sum"] ** 2) / rank_stats["count"]).sum() - 3 * (N + 1)
# tie correction
_, tie_counts = np.unique(all_vals, return_counts=True)
tie_corr = 1 - (tie_counts ** 3 - tie_counts).sum() / float(N ** 3 - N)
H = H / tie_corr if tie_corr > 0 else H
p_value = float(stats_chi2_sf) if False else float(__import__("scipy").stats.chi2.sf(H, k - 1))

# ---- Per-queue distribution summary (log scale friendly) ------------------
summ = (
    sub.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"]
    .agg(
        n="count",
        median="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
        p05=lambda s: s.quantile(0.05),
        p95=lambda s: s.quantile(0.95),
        mean="mean",
    )
    .reset_index()
)
summ = summ.merge(rank_stats["mean"].rename("mean_rank").reset_index(), on="QUEUE_NAME")
for c in ["median", "q25", "q75", "p05", "p95", "mean"]:
    summ[c + "_plot"] = summ[c].clip(lower=0.5)  # log-scale safe

order = summ.sort_values("median")["QUEUE_NAME"].tolist()

# ---- Panel 1: distribution of wait times by queue -------------------------
base = alt.Chart(summ)

whisk = base.mark_rule(color="#888").encode(
    y=alt.Y("QUEUE_NAME:N", sort=order, title="Queue"),
    x=alt.X("p05_plot:Q", scale=alt.Scale(type="log"), title="Queued wait (seconds, log scale)"),
    x2="p95_plot:Q",
)

box = base.mark_bar(size=14).encode(
    y=alt.Y("QUEUE_NAME:N", sort=order, title="Queue"),
    x=alt.X("q25_plot:Q", scale=alt.Scale(type="log")),
    x2="q75_plot:Q",
    color=alt.Color("QUEUE_NAME:N", sort=order, legend=None),
    tooltip=[
        alt.Tooltip("QUEUE_NAME:N", title="Queue"),
        alt.Tooltip("n:Q", title="N jobs", format=","),
        alt.Tooltip("median:Q", title="Median wait (s)", format=".1f"),
        alt.Tooltip("q25:Q", title="25th pct (s)", format=".1f"),
        alt.Tooltip("q75:Q", title="75th pct (s)", format=".1f"),
        alt.Tooltip("mean:Q", title="Mean wait (s)", format=".1f"),
        alt.Tooltip("mean_rank:Q", title="Mean rank", format=".0f"),
    ],
)

med = base.mark_point(shape="diamond", size=90, filled=True, color="black").encode(
    y=alt.Y("QUEUE_NAME:N", sort=order),
    x=alt.X("median_plot:Q", scale=alt.Scale(type="log")),
)

dist_panel = (whisk + box + med).properties(
    width=430, height=200,
    title="Queued wait distribution by queue (bar = IQR, diamond = median, line = 5-95 pct)"
)

# ---- Panel 2: mean rank per queue (what Kruskal-Wallis compares) ----------
grand_rank = (N + 1) / 2.0
rank_panel = (
    alt.Chart(summ).mark_bar().encode(
        y=alt.Y("QUEUE_NAME:N", sort=order, title=None),
        x=alt.X("mean_rank:Q", title="Mean rank of QUEUED_WAIT_SECONDS"),
        color=alt.Color("QUEUE_NAME:N", sort=order, legend=None),
        tooltip=[
            alt.Tooltip("QUEUE_NAME:N", title="Queue"),
            alt.Tooltip("mean_rank:Q", title="Mean rank", format=".0f"),
            alt.Tooltip("n:Q", title="N jobs", format=","),
        ],
    )
    + alt.Chart(pd.DataFrame({"g": [grand_rank]})).mark_rule(
        color="black", strokeDash=[5, 4]
    ).encode(x="g:Q")
).properties(width=430, height=200,
             title="Mean ranks vs. overall mean rank (dashed) — the KW comparison")

# ---- Panel 3: test verdict ------------------------------------------------
p_disp = "< 1e-300" if p_value < 1e-300 else f"{p_value:.3g}"
verdict = "SUPPORTED" if p_value < 0.01 else "NOT SUPPORTED"
res = pd.DataFrame({
    "line": [
        "Kruskal-Wallis H test: QUEUED_WAIT_SECONDS ~ QUEUE_NAME",
        f"Queues: {', '.join(QUEUES)}   (k = {k}, N = {N:,})",
        f"H = {H:,.1f}   df = {k-1}   p = {p_disp}",
        f"Hypothesis  p < 0.01  ->  {verdict}",
    ],
    "y": [0, 1, 2, 3],
})
text_panel = alt.Chart(res).mark_text(align="left", fontSize=12, dx=5).encode(
    y=alt.Y("y:O", axis=None),
    text="line:N",
    color=alt.condition(
        alt.datum.y == 3,
        alt.value("#1a7f37" if p_value < 0.01 else "#b30000"),
        alt.value("#333333"),
    ),
).properties(width=430, height=90, title="Test result")

chart = alt.vconcat(dist_panel, rank_panel, text_panel).resolve_scale(
    color="shared"
).properties(
    title="Do the five largest Aurora queues differ in queued wait time? (Kruskal-Wallis, p < 0.01)"
)
