
import numpy as np
import pandas as pd
import altair as alt

QUEUES = ["tiny", "nre-priority", "diag", "debug", "lustre_scaling"]

d = df[df["QUEUE_NAME"].isin(QUEUES)][["QUEUE_NAME", "QUEUED_WAIT_SECONDS"]].dropna().copy()
d["QUEUED_WAIT_SECONDS"] = pd.to_numeric(d["QUEUED_WAIT_SECONDS"], errors="coerce")
d = d.dropna()

# ---- Kruskal-Wallis H with tie correction (rank-based ANOVA) ----
N = len(d)
d["rank"] = d["QUEUED_WAIT_SECONDS"].rank(method="average")

grp = d.groupby("QUEUE_NAME")["rank"].agg(["count", "mean"])
grand_mean_rank = (N + 1) / 2.0

H = 12.0 / (N * (N + 1)) * np.sum(grp["count"].values * (grp["mean"].values - grand_mean_rank) ** 2)

# tie correction
tie_counts = d["QUEUED_WAIT_SECONDS"].value_counts().values.astype(float)
tie_term = np.sum(tie_counts ** 3 - tie_counts)
C = 1.0 - tie_term / (N ** 3 - N)
H_corrected = H / C if C > 0 else H

k = grp.shape[0]
dof = k - 1


# ---- chi-square upper-tail p-value (regularized incomplete gamma, numpy only) ----
def _gammainc_lower_reg(a, x):
    """Regularized lower incomplete gamma P(a, x) via series / continued fraction."""
    if x <= 0:
        return 0.0
    gln = float(np.log(np.abs(np.random.gamma(a))) if a < 170 else 0.0)
    if a >= 170:
        # log-gamma via Stirling for large a
        gln = (a - 0.5) * np.log(a) - a + 0.5 * np.log(2 * np.pi) + 1.0 / (12 * a)
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        delta = s
        for _ in range(10000):
            ap += 1.0
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-16:
                break
        return s * np.exp(-x + a * np.log(x) - gln)
    else:
        tiny = 1e-300
        b = x + 1.0 - a
        c = 1.0 / tiny
        dd = 1.0 / b
        h = dd
        for i in range(1, 10000):
            an = -i * (i - a)
            b += 2.0
            dd = an * dd + b
            if abs(dd) < tiny:
                dd = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            dd = 1.0 / dd
            delt = dd * c
            h *= delt
            if abs(delt - 1.0) < 1e-16:
                break
        q = np.exp(-x + a * np.log(x) - gln) * h
        return 1.0 - q


p_value = 1.0 - _gammainc_lower_reg(dof / 2.0, H_corrected / 2.0)
p_value = float(max(p_value, 0.0))

# ---- summary table for plotting ----
summary = grp.reset_index().rename(columns={"count": "n_jobs", "mean": "mean_rank"})
med = d.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"].median().rename("median_wait_seconds")
summary = summary.merge(med, on="QUEUE_NAME")
summary["grand_mean_rank"] = grand_mean_rank
summary["rank_shift"] = summary["mean_rank"] - grand_mean_rank
summary["label"] = (
    summary["QUEUE_NAME"]
    + "  (n=" + summary["n_jobs"].astype(int).astype(str)
    + ", median=" + summary["median_wait_seconds"].round(0).astype(int).astype(str) + "s)"
)

p_txt = "p < 1e-300" if p_value < 1e-300 else "p = {:.3g}".format(p_value)
decision = "REJECT H0 at alpha=0.01" if p_value < 0.01 else "FAIL TO REJECT H0 at alpha=0.01"
title_txt = "Kruskal-Wallis: H = {:.1f}, df = {}, {} -> {}".format(H_corrected, dof, p_txt, decision)

order = summary.sort_values("mean_rank", ascending=False)["label"].tolist()

bars = (
    alt.Chart(summary)
    .mark_bar()
    .encode(
        x=alt.X("mean_rank:Q", title="Mean mid-rank of QUEUED_WAIT_SECONDS (all 5 queues pooled)",
                scale=alt.Scale(zero=False)),
        y=alt.Y("label:N", sort=order, title="Queue"),
        color=alt.Color("rank_shift:Q", title="Mean rank - grand mean rank",
                        scale=alt.Scale(scheme="redblue", domainMid=0)),
        tooltip=[
            alt.Tooltip("QUEUE_NAME:N", title="Queue"),
            alt.Tooltip("n_jobs:Q", title="n jobs", format=","),
            alt.Tooltip("median_wait_seconds:Q", title="Median wait (s)", format=".0f"),
            alt.Tooltip("mean_rank:Q", title="Mean rank", format=".0f"),
            alt.Tooltip("grand_mean_rank:Q", title="Grand mean rank", format=".0f"),
        ],
    )
)

ref = (
    alt.Chart(summary)
    .mark_rule(color="black", strokeDash=[6, 4], size=2)
    .encode(x=alt.X("grand_mean_rank:Q"),
            tooltip=alt.Tooltip("grand_mean_rank:Q", title="Grand mean rank (H0 expectation)", format=".0f"))
)

labels = (
    alt.Chart(summary)
    .mark_text(align="left", dx=4, color="black")
    .encode(
        x=alt.X("mean_rank:Q"),
        y=alt.Y("label:N", sort=order),
        text=alt.Text("median_wait_seconds:Q", format=".0f"),
    )
)

chart = (
    (bars + ref + labels)
    .properties(width=620, height=260, title=title_txt)
)
