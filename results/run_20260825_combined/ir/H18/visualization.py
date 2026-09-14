
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.nonparametric import rank_compare_2indep

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# 1. Apply the hypothesis predicate
#    state_simple = "COMPLETED" AND (cpu_eff <= 0.030006 OR cpu_eff >= 0.922936)
# ---------------------------------------------------------------
LOW_CUT = 0.030006
HIGH_CUT = 0.922936

work = df[["state_simple", "cpu_eff", "queue_wait"]].copy()
work["cpu_eff"] = pd.to_numeric(work["cpu_eff"], errors="coerce").astype("float64")
work["queue_wait"] = pd.to_numeric(work["queue_wait"], errors="coerce").astype("float64")
work["state_simple"] = work["state_simple"].astype(str)

work = work.dropna(subset=["cpu_eff", "queue_wait"])
work = work[work["state_simple"] == "COMPLETED"]
work = work[(work["cpu_eff"] <= LOW_CUT) | (work["cpu_eff"] >= HIGH_CUT)]

work["eff_group"] = np.where(
    work["cpu_eff"] <= LOW_CUT,
    "Low cpu_eff (<= 0.030006)",
    "High cpu_eff (>= 0.922936)",
)

low_vals = work.loc[work["eff_group"].str.startswith("Low"), "queue_wait"].to_numpy(dtype=float)
high_vals = work.loc[work["eff_group"].str.startswith("High"), "queue_wait"].to_numpy(dtype=float)

# ---------------------------------------------------------------
# 2. Mann-Whitney U (rank based two-sample test) via statsmodels
# ---------------------------------------------------------------
if len(low_vals) > 1 and len(high_vals) > 1:
    res = rank_compare_2indep(low_vals, high_vals)
    p_value = float(res.pvalue)
    # probability that a random Low job waits longer than a random High job
    prob_superior = float(res.prob1)
else:
    p_value = float("nan")
    prob_superior = float("nan")

significant = bool(np.isfinite(p_value) and p_value < 0.01)

# ---------------------------------------------------------------
# 3. Build empirical CDF curves (subsample the quantile grid for speed)
# ---------------------------------------------------------------
grid = np.linspace(0.0, 1.0, 201)
ecdf_rows = []
for label, vals in [
    ("Low cpu_eff (<= 0.030006)", low_vals),
    ("High cpu_eff (>= 0.922936)", high_vals),
]:
    if len(vals) == 0:
        continue
    qs = np.quantile(vals, grid)
    for g, q in zip(grid, qs):
        ecdf_rows.append(
            {
                "eff_group": label,
                "queue_wait_seconds": float(q),
                "log10_queue_wait": float(np.log10(q + 1.0)),
                "cumulative_proportion": float(g),
                "n_jobs": int(len(vals)),
            }
        )

ecdf_df = pd.DataFrame(ecdf_rows)

median_df = pd.DataFrame(
    [
        {
            "eff_group": label,
            "median_queue_wait_seconds": float(np.median(vals)),
            "log10_queue_wait": float(np.log10(np.median(vals) + 1.0)),
            "n_jobs": int(len(vals)),
        }
        for label, vals in [
            ("Low cpu_eff (<= 0.030006)", low_vals),
            ("High cpu_eff (>= 0.922936)", high_vals),
        ]
        if len(vals) > 0
    ]
)

color_scale = alt.Scale(
    domain=["Low cpu_eff (<= 0.030006)", "High cpu_eff (>= 0.922936)"],
    range=["#1f77b4", "#d62728"],
)

ecdf_lines = (
    alt.Chart(ecdf_df)
    .mark_line(strokeWidth=2.5)
    .encode(
        x=alt.X(
            "log10_queue_wait:Q",
            title="Queue wait  [log10(seconds + 1)]",
            scale=alt.Scale(zero=False, nice=False),
        ),
        y=alt.Y(
            "cumulative_proportion:Q",
            title="Empirical cumulative proportion of jobs",
            scale=alt.Scale(domain=[0, 1]),
        ),
        color=alt.Color(
            "eff_group:N",
            title="CPU-efficiency tail group",
            scale=color_scale,
            legend=alt.Legend(orient="bottom-right"),
        ),
        tooltip=[
            alt.Tooltip("eff_group:N", title="Group"),
            alt.Tooltip("queue_wait_seconds:Q", title="Queue wait (s)", format=",.0f"),
            alt.Tooltip("cumulative_proportion:Q", title="Cum. proportion", format=".3f"),
            alt.Tooltip("n_jobs:Q", title="n jobs", format=","),
        ],
    )
)

median_rules = (
    alt.Chart(median_df)
    .mark_rule(strokeDash=[6, 4], strokeWidth=2)
    .encode(
        x=alt.X("log10_queue_wait:Q"),
        color=alt.Color("eff_group:N", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("eff_group:N", title="Group"),
            alt.Tooltip("median_queue_wait_seconds:Q", title="Median wait (s)", format=",.0f"),
            alt.Tooltip("n_jobs:Q", title="n jobs", format=","),
        ],
    )
)

verdict = "SUPPORTED" if significant else "NOT SUPPORTED"
p_txt = "p < 1e-300" if (np.isfinite(p_value) and p_value < 1e-300) else f"p = {p_value:.3g}"
annot_lines = [
    f"Mann-Whitney U (rank test) on queue_wait, COMPLETED jobs, cpu_eff tails:  {p_txt}",
    f"Hypothesis p < 0.01  ->  {verdict}",
    f"P(Low-eff job waits longer than High-eff job) = {prob_superior:.3f}   (0.5 = no difference)",
    f"n(low) = {len(low_vals):,}    n(high) = {len(high_vals):,}",
]
annot_df = pd.DataFrame(
    {"label": annot_lines, "ypos": [0.99, 0.93, 0.87, 0.81]}
)

annotation = (
    alt.Chart(annot_df)
    .mark_text(align="left", fontSize=11, color="black")
    .encode(
        x=alt.value(12),
        y=alt.Y("ypos:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
        text=alt.Text("label:N"),
    )
)

chart = (
    (ecdf_lines + median_rules + annotation)
    .properties(
        width=640,
        height=380,
        title=alt.TitleParams(
            text="Do queue waits differ between the low- and high-CPU-efficiency tails of COMPLETED jobs?",
            subtitle="Empirical CDFs of queue_wait; dashed rules = group medians; Mann-Whitney U p-value tested against 0.01",
            fontSize=13,
        ),
    )
    .resolve_scale(color="shared")
)
