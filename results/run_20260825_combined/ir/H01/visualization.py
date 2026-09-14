
import numpy as np
import pandas as pd
import altair as alt

QUEUES = ["tiny", "nre-priority", "diag", "debug", "lustre_scaling"]

d = df[df["QUEUE_NAME"].isin(QUEUES)][["QUEUE_NAME", "QUEUED_WAIT_SECONDS"]].dropna().copy()
d["QUEUED_WAIT_SECONDS"] = pd.to_numeric(d["QUEUED_WAIT_SECONDS"], errors="coerce")
d = d.dropna()

# Reference value for the underspecified referent (ᚦ): the pooled median across
# all five queues. The hypothesis MEDIAN(QUEUED_WAIT_SECONDS) != ᚦ ACROSS queues
# is evaluated by asking whether each queue's median differs from this reference.
pooled_median = float(d["QUEUED_WAIT_SECONDS"].median())

# Bootstrap CIs for each queue median (nonparametric uncertainty on the median)
rng = np.random.default_rng(0)
n_boot = 1000
rows = []
for q, g in d.groupby("QUEUE_NAME"):
    vals = g["QUEUED_WAIT_SECONDS"].to_numpy()
    n = vals.size
    # cap resample size for very large groups to keep it tractable
    idx = rng.integers(0, n, size=(n_boot, min(n, 20000)))
    boots = np.median(vals[idx], axis=1)
    med = float(np.median(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append({
        "QUEUE_NAME": q,
        "median_wait": med,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_jobs": int(n),
        "diff_from_pooled": med - pooled_median,
    })

summary = pd.DataFrame(rows)
summary["differs_from_reference"] = np.where(
    (summary["ci_low"] > pooled_median) | (summary["ci_high"] < pooled_median),
    "Differs (95% CI excludes reference)",
    "Not distinguishable",
)
summary["median_label"] = summary["median_wait"].round(1).astype(str) + " s (n=" + summary["n_jobs"].astype(str) + ")"
summary = summary.sort_values("median_wait", ascending=False)
order = summary["QUEUE_NAME"].tolist()

base = alt.Chart(summary)

bars = base.mark_bar().encode(
    x=alt.X("median_wait:Q", title="Median QUEUED_WAIT_SECONDS"),
    y=alt.Y("QUEUE_NAME:N", sort=order, title="Queue"),
    color=alt.Color("differs_from_reference:N", title="vs. reference median",
                    scale=alt.Scale(scheme="set2")),
    tooltip=[
        alt.Tooltip("QUEUE_NAME:N", title="Queue"),
        alt.Tooltip("median_wait:Q", title="Median wait (s)", format=".1f"),
        alt.Tooltip("ci_low:Q", title="CI low", format=".1f"),
        alt.Tooltip("ci_high:Q", title="CI high", format=".1f"),
        alt.Tooltip("diff_from_pooled:Q", title="Diff from reference (s)", format=".1f"),
        alt.Tooltip("n_jobs:Q", title="Jobs"),
    ],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    x="ci_low:Q",
    x2="ci_high:Q",
    y=alt.Y("QUEUE_NAME:N", sort=order),
)

labels = base.mark_text(align="left", dx=6, baseline="middle").encode(
    x="median_wait:Q",
    y=alt.Y("QUEUE_NAME:N", sort=order),
    text="median_label:N",
)

ref = alt.Chart(pd.DataFrame({"ref": [pooled_median]})).mark_rule(
    color="red", strokeDash=[6, 4], strokeWidth=2
).encode(x="ref:Q", tooltip=alt.Tooltip("ref:Q", title="Reference (pooled) median", format=".1f"))

chart = (bars + ci + ref + labels).properties(
    width=620,
    height=260,
    title=[
        "Median queued wait by queue vs. reference (pooled) median",
        "Hypothesis: MEDIAN(QUEUED_WAIT_SECONDS) != \u16a6 ACROSS EACH(QUEUE_NAME)",
        f"Reference pooled median = {pooled_median:.1f} s; bars show 95% bootstrap CIs of each queue median",
    ],
)
