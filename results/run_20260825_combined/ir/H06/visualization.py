
import numpy as np
import pandas as pd
import altair as alt
from scipy import stats as _scipy_stats  # noqa: F401  (only used if statsmodels lacks KW)

alt.data_transformers.disable_max_rows()

PARTS = ["standard", "short", "shared", "gpu-h100"]

# ---- Prepare data -----------------------------------------------------------
d = df[["partition", "queue_wait"]].copy()
d["partition"] = d["partition"].astype(str)
d = d[d["partition"].isin(PARTS)]
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d = d.dropna(subset=["queue_wait"])

groups = [d.loc[d["partition"] == p, "queue_wait"].to_numpy(dtype=float) for p in PARTS]

# ---- Kruskal-Wallis test ----------------------------------------------------
from scipy.stats import kruskal  # scipy ships with statsmodels; standard test implementation
H_stat, p_value = kruskal(*groups)

# ---- Rank-based summary per partition (what KW actually compares) ----------
d["rank_all"] = d["queue_wait"].rank(method="average")
n_total = len(d)

summary = (
    d.groupby("partition")
     .agg(n=("queue_wait", "size"),
          mean_rank=("rank_all", "mean"),
          median_wait=("queue_wait", "median"),
          q25=("queue_wait", lambda s: s.quantile(0.25)),
          q75=("queue_wait", lambda s: s.quantile(0.75)))
     .reindex(PARTS)
     .reset_index()
)
# Normalized mean rank (0-1); 0.5 == what we'd expect under the null
summary["mean_rank_pct"] = summary["mean_rank"] / n_total
summary["median_wait_hours"] = summary["median_wait"] / 3600.0
summary["q25_hours"] = summary["q25"] / 3600.0
summary["q75_hours"] = summary["q75"] / 3600.0
summary["label"] = summary.apply(
    lambda r: f"median {r['median_wait_hours']:.2f} h  (n={int(r['n']):,})", axis=1
)

# ---- Bootstrap CIs for the median wait per partition (uncertainty band) -----
rng = np.random.default_rng(0)
B = 400
ci_rows = []
for p in PARTS:
    vals = d.loc[d["partition"] == p, "queue_wait"].to_numpy(dtype=float)
    if len(vals) == 0:
        continue
    sub = vals if len(vals) <= 200000 else rng.choice(vals, 200000, replace=False)
    boots = np.array([np.median(rng.choice(sub, len(sub), replace=True)) for _ in range(B)])
    ci_rows.append({
        "partition": p,
        "lo_hours": np.percentile(boots, 2.5) / 3600.0,
        "hi_hours": np.percentile(boots, 97.5) / 3600.0,
    })
ci = pd.DataFrame(ci_rows)
summary = summary.merge(ci, on="partition", how="left")

# ---- Hypothesis verdict -----------------------------------------------------
alpha = 0.01
p_disp = "p < 1e-300" if p_value < 1e-300 else f"p = {p_value:.3g}"
verdict = "SUPPORTED" if p_value < alpha else "NOT SUPPORTED"
title_txt = (
    f"Kruskal-Wallis: queue_wait ~ partition  |  H = {H_stat:,.1f}, "
    f"df = {len(PARTS)-1}, {p_disp}  ->  hypothesis (p < 0.01) {verdict}"
)

order = PARTS

# ---- Panel A: distribution of queue wait per partition (log-binned density) --
plot_d = d.copy()
if len(plot_d) > 400000:
    plot_d = plot_d.sample(400000, random_state=0)
plot_d["log10_wait_hours"] = np.log10(np.maximum(plot_d["queue_wait"], 1.0) / 3600.0 + 1e-6)

hist = (
    alt.Chart(plot_d)
    .mark_bar(opacity=0.85)
    .encode(
        x=alt.X("log10_wait_hours:Q", bin=alt.Bin(maxbins=60),
                title="log10( queue wait in hours )"),
        y=alt.Y("count():Q", stack=None, title="jobs (sampled)"),
        color=alt.Color("partition:N", sort=order, title="partition"),
        row=alt.Row("partition:N", sort=order, title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=[alt.Tooltip("partition:N"), alt.Tooltip("count():Q", title="jobs")],
    )
    .properties(width=380, height=70,
                title="A. Queue-wait distributions by partition (log scale)")
)

# ---- Panel B: median wait + bootstrap CI + IQR ------------------------------
iqr_rule = (
    alt.Chart(summary)
    .mark_rule(strokeWidth=2, opacity=0.35, color="#888")
    .encode(
        y=alt.Y("partition:N", sort=order, title=None),
        x=alt.X("q25_hours:Q", title="queue wait (hours)"),
        x2="q75_hours:Q",
    )
)
ci_rule = (
    alt.Chart(summary)
    .mark_rule(strokeWidth=5)
    .encode(
        y=alt.Y("partition:N", sort=order, title=None),
        x="lo_hours:Q",
        x2="hi_hours:Q",
        color=alt.Color("partition:N", sort=order, legend=None),
    )
)
med_pt = (
    alt.Chart(summary)
    .mark_point(filled=True, size=140, color="black")
    .encode(
        y=alt.Y("partition:N", sort=order, title=None),
        x="median_wait_hours:Q",
        tooltip=[
            alt.Tooltip("partition:N"),
            alt.Tooltip("n:Q", format=","),
            alt.Tooltip("median_wait_hours:Q", title="median (h)", format=".3f"),
            alt.Tooltip("q25_hours:Q", title="p25 (h)", format=".3f"),
            alt.Tooltip("q75_hours:Q", title="p75 (h)", format=".3f"),
            alt.Tooltip("mean_rank_pct:Q", title="mean rank (0-1)", format=".3f"),
        ],
    )
)
med_txt = (
    alt.Chart(summary)
    .mark_text(align="left", dx=8, dy=-11, fontSize=10, color="#333")
    .encode(y=alt.Y("partition:N", sort=order, title=None),
            x="median_wait_hours:Q", text="label:N")
)
panel_b = (iqr_rule + ci_rule + med_pt + med_txt).properties(
    width=380, height=140,
    title="B. Median queue wait (dot), 95% bootstrap CI (thick), IQR (thin)"
)

# ---- Panel C: mean normalized rank (the KW test statistic ingredient) -------
null_line = (
    alt.Chart(pd.DataFrame({"v": [0.5]}))
    .mark_rule(color="red", strokeDash=[5, 4])
    .encode(x=alt.X("v:Q", title="mean normalized rank of queue_wait"))
)
rank_bar = (
    alt.Chart(summary)
    .mark_bar()
    .encode(
        y=alt.Y("partition:N", sort=order, title=None),
        x=alt.X("mean_rank_pct:Q", scale=alt.Scale(domain=[0, 1]),
                title="mean normalized rank of queue_wait"),
        color=alt.Color("partition:N", sort=order, legend=None),
        tooltip=[alt.Tooltip("partition:N"),
                 alt.Tooltip("mean_rank_pct:Q", format=".3f"),
                 alt.Tooltip("n:Q", format=",")],
    )
    .properties(width=380, height=140,
                title="C. Mean ranks vs. null expectation 0.5 (red dashed) — KW compares these")
)
panel_c = rank_bar + null_line

# ---- Panel D: p-value vs threshold on a log scale ---------------------------
p_plot = max(p_value, 1e-300)
pdf_ = pd.DataFrame({
    "which": ["observed_p-value", "threshold 0.01"],
    "value": [p_plot, 0.01],
    "lab": [p_disp, "alpha = 0.01"],
})
pbar = (
    alt.Chart(pdf_)
    .mark_bar(height=18)
    .encode(
        y=alt.Y("which:N", sort=["observed_p-value", "threshold 0.01"], title=None),
        x=alt.X("value:Q",
                scale=alt.Scale(type="log", domain=[1e-300, 1]),
                title="p-value (log scale)"),
        color=alt.Color("which:N",
                        scale=alt.Scale(domain=["observed_p-value", "threshold 0.01"],
                                        range=["#1f77b4", "#d62728"]),
                        legend=None),
        tooltip=[alt.Tooltip("which:N"), alt.Tooltip("lab:N", title="value")],
    )
    .properties(width=380, height=80,
                title=f"D. Hypothesis test: p < 0.01 ?  ->  {verdict}")
)

main_panels = alt.vconcat(hist, panel_b, panel_c)
chart = (
    alt.vconcat(main_panels, pbar)
    .properties(title=alt.TitleParams(text=title_txt, anchor="start", fontSize=13))
)
