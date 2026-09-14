
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
import statsmodels.formula.api as smf

alt.data_transformers.disable_max_rows()

queues = ["tiny", "nre-priority", "diag", "debug", "lustre_scaling"]

d = df[df["QUEUE_NAME"].isin(queues)][["QUEUE_NAME", "QUEUED_WAIT_SECONDS"]].dropna().copy()
d = d.rename(columns={"QUEUE_NAME": "queue", "QUEUED_WAIT_SECONDS": "wait"})
d["wait"] = pd.to_numeric(d["wait"], errors="coerce")
d = d.dropna(subset=["wait"])

# ---- Kruskal-Wallis-style rank ANOVA (nonparametric test of median/location differences)
d["rank_wait"] = d["wait"].rank()
model = smf.ols("rank_wait ~ C(queue)", data=d).fit()
anova = sm.stats.anova_lm(model, typ=2)
F_stat = float(anova["F"].iloc[0])
p_val = float(anova["PR(>F)"].iloc[0])

# ---- Bootstrap 95% CIs for the median wait in each queue
rng = np.random.default_rng(0)
B = 500
rows = []
for q, g in d.groupby("queue"):
    vals = g["wait"].to_numpy()
    n = len(vals)
    med = float(np.median(vals))
    boot_n = min(n, 20000)  # cap resample size for speed on very large groups
    boots = np.median(rng.choice(vals, size=(B, boot_n), replace=True), axis=1)
    rows.append({
        "queue": q,
        "median_wait": med,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_jobs": int(n),
    })

summ = pd.DataFrame(rows).sort_values("median_wait", ascending=False)
summ["label"] = summ["median_wait"].round(1).astype(str) + " s (n=" + summ["n_jobs"].astype(str) + ")"

order = summ["queue"].tolist()

base = alt.Chart(summ)

bars = base.mark_bar(color="#4c78a8").encode(
    x=alt.X("median_wait:Q", title="Median queued wait (seconds)"),
    y=alt.Y("queue:N", sort=order, title="Queue name"),
    tooltip=[
        alt.Tooltip("queue:N", title="Queue"),
        alt.Tooltip("median_wait:Q", title="Median wait (s)", format=".1f"),
        alt.Tooltip("ci_low:Q", title="95% CI low", format=".1f"),
        alt.Tooltip("ci_high:Q", title="95% CI high", format=".1f"),
        alt.Tooltip("n_jobs:Q", title="N jobs", format=","),
    ],
)

ci = base.mark_rule(color="black", size=2).encode(
    x="ci_low:Q",
    x2="ci_high:Q",
    y=alt.Y("queue:N", sort=order),
)

labels = base.mark_text(align="left", dx=6, color="black").encode(
    x="ci_high:Q",
    y=alt.Y("queue:N", sort=order),
    text="label:N",
)

chart = (bars + ci + labels).properties(
    width=520,
    height=240,
    title={
        "text": "Median queued wait differs sharply across Aurora queues",
        "subtitle": [
            "Bars = group medians; black rules = bootstrap 95% CI (500 resamples).",
            f"Rank-based ANOVA (Kruskal-Wallis equivalent): F = {F_stat:,.1f}, p = {p_val:.3g}"
            + ("  -> medians differ significantly" if p_val < 0.05 else "  -> no significant difference"),
        ],
    },
)
