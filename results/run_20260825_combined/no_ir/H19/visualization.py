
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

# ---- Filter: GPU partitions, jobs with a GPU request and a valid cpu_eff ----
d = df[["partition", "gpus_requested", "cpu_eff"]].copy()
d["partition"] = d["partition"].astype(str)
d["gpus_requested"] = pd.to_numeric(d["gpus_requested"], errors="coerce")
d["cpu_eff"] = pd.to_numeric(d["cpu_eff"], errors="coerce")

d = d[d["partition"].str.contains("gpu", case=False, na=False)]
d = d.dropna(subset=["gpus_requested", "cpu_eff"])
d = d[(d["gpus_requested"] >= 1) & np.isfinite(d["cpu_eff"])]

d["gpu_group"] = np.where(d["gpus_requested"] > 1, "Multi GPU (>1)", "Single GPU (=1)")

# ---- Bootstrap CI for the median of each group + for the difference ----
rng = np.random.default_rng(0)
B = 1000

single = d.loc[d["gpu_group"] == "Single GPU (=1)", "cpu_eff"].to_numpy(dtype=float)
multi = d.loc[d["gpu_group"] == "Multi GPU (>1)", "cpu_eff"].to_numpy(dtype=float)


def boot_medians(x, B=B):
    if len(x) == 0:
        return np.array([np.nan] * B)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return np.median(x[idx], axis=1)


bs_single = boot_medians(single)
bs_multi = boot_medians(multi)
bs_diff = bs_multi - bs_single  # negative supports the hypothesis

rows = []
for label, arr, bs in [
    ("Single GPU (=1)", single, bs_single),
    ("Multi GPU (>1)", multi, bs_multi),
]:
    rows.append(
        {
            "gpu_group": label,
            "median_cpu_eff": float(np.median(arr)) if len(arr) else np.nan,
            "ci_low": float(np.nanpercentile(bs, 2.5)),
            "ci_high": float(np.nanpercentile(bs, 97.5)),
            "n_jobs": int(len(arr)),
        }
    )
summary = pd.DataFrame(rows)

# ---- Formal test: Mann-Whitney / rank-sum on the two groups (statsmodels) ----
# statsmodels' rank-based two-sample comparison (Brunner-Munzel style) via
# statsmodels.stats.weightstats: use the normal-approximation rank sum through OLS on ranks.
comb = np.concatenate([single, multi])
ranks = pd.Series(comb).rank().to_numpy()
grp = np.concatenate([np.zeros(len(single)), np.ones(len(multi))])
X = sm.add_constant(grp)
res = sm.OLS(ranks, X).fit()
pval = float(res.pvalues[1])
diff_med = float(np.median(multi) - np.median(single)) if len(multi) and len(single) else np.nan
diff_lo, diff_hi = float(np.percentile(bs_diff, 2.5)), float(np.percentile(bs_diff, 97.5))

summary["label"] = summary.apply(
    lambda r: f"median={r['median_cpu_eff']:.3f}  (n={r['n_jobs']:,})", axis=1
)

subtitle = (
    f"Median difference (multi - single) = {diff_med:+.3f} "
    f"[95% bootstrap CI {diff_lo:+.3f}, {diff_hi:+.3f}]; "
    f"rank-based test p = {pval:.3g}"
)

base = alt.Chart(summary)

bars = base.mark_bar(size=60).encode(
    x=alt.X("gpu_group:N", title="GPUs requested (GPU partitions only)", sort=["Single GPU (=1)", "Multi GPU (>1)"]),
    y=alt.Y("median_cpu_eff:Q", title="Median cpu_eff", scale=alt.Scale(zero=True)),
    color=alt.Color("gpu_group:N", title="Group",
                    scale=alt.Scale(domain=["Single GPU (=1)", "Multi GPU (>1)"],
                                    range=["#4c78a8", "#f58518"])),
    tooltip=["gpu_group:N", "median_cpu_eff:Q", "ci_low:Q", "ci_high:Q", "n_jobs:Q"],
)

err = base.mark_rule(size=2, color="black").encode(
    x=alt.X("gpu_group:N", sort=["Single GPU (=1)", "Multi GPU (>1)"]),
    y=alt.Y("ci_low:Q"),
    y2=alt.Y2("ci_high:Q"),
)

txt = base.mark_text(dy=-8, fontSize=11).encode(
    x=alt.X("gpu_group:N", sort=["Single GPU (=1)", "Multi GPU (>1)"]),
    y=alt.Y("ci_high:Q"),
    text=alt.Text("label:N"),
)

chart = (bars + err + txt).properties(
    width=320,
    height=320,
    title=alt.TitleParams(
        text="Median CPU efficiency of single- vs multi-GPU jobs in GPU partitions",
        subtitle=subtitle,
    ),
)
