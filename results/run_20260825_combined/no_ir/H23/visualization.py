
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---- Build host-hour aggregates ----
d = df[["HOST", "TIMESTAMP", "GPU_MEMORY_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]].copy()
d["TIMESTAMP"] = pd.to_datetime(d["TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["TIMESTAMP", "GPU_MEMORY_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"])
d["HOUR"] = d["TIMESTAMP"].dt.floor("h")

hh = (
    d.groupby(["HOST", "HOUR"], observed=True)
     .agg(med_mem=("GPU_MEMORY_UTILIZATION_AVG", "median"),
          med_pow=("GPU_POWER_USAGE_AVG", "median"),
          n=("GPU_POWER_USAGE_AVG", "size"))
     .reset_index()
)
hh = hh[hh["n"] >= 5]

hh["Group"] = np.where(hh["med_mem"] >= 24, "median mem util >= 24", "median mem util < 24")

hi = hh.loc[hh["Group"] == "median mem util >= 24", "med_pow"].to_numpy()
lo = hh.loc[hh["Group"] == "median mem util < 24", "med_pow"].to_numpy()

# ---- Bootstrap CIs for group medians (numpy only) ----
rng = np.random.default_rng(0)
B = 1000

def boot_median_ci(x, B=1000, size_cap=200000):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    if x.size > size_cap:
        xs = rng.choice(x, size=size_cap, replace=False)
    else:
        xs = x
    idx = rng.integers(0, xs.size, size=(B, xs.size))
    meds = np.median(xs[idx], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))

rows = []
for label, arr in [("median mem util < 24", lo), ("median mem util >= 24", hi)]:
    m, l, u = boot_median_ci(arr, B=B)
    rows.append({"Group": label, "median_power": m, "ci_low": l, "ci_high": u, "n_host_hours": int(arr.size)})
summary = pd.DataFrame(rows)

# ---- Formal test: Mann-Whitney style comparison via statsmodels rank-based OLS (robust) ----
# Rank-transform outcome and regress on group indicator with HC3 robust SE (equivalent in spirit to a
# rank-sum test of stochastic dominance / median shift).
test_df = hh[["med_pow", "Group"]].copy()
test_df["rank_pow"] = test_df["med_pow"].rank()
X = sm.add_constant((test_df["Group"] == "median mem util >= 24").astype(float).rename("high_mem"))
res = sm.OLS(test_df["rank_pow"], X).fit(cov_type="HC3")
coef = res.params["high_mem"]
pval = res.pvalues["high_mem"]

diff = summary.loc[summary["Group"] == "median mem util >= 24", "median_power"].iloc[0] - \
       summary.loc[summary["Group"] == "median mem util < 24", "median_power"].iloc[0]

pstr = "p < 0.001" if pval < 1e-3 else "p = %.3f" % pval
annot = pd.DataFrame([{
    "label": "Median difference (high - low) = %.1f W   |   rank-regression %s   |   n = %d host-hours"
             % (diff, pstr, len(test_df))
}])

# ---- Visualization: distribution of host-hour median power by group + median with bootstrap CI ----
base = alt.Chart(hh.sample(min(len(hh), 60000), random_state=1))

density = base.transform_density(
    "med_pow", groupby=["Group"], as_=["med_pow", "density"], extent=[0, 500], steps=200
).mark_area(opacity=0.45).encode(
    x=alt.X("med_pow:Q", title="Host-hour median GPU_POWER_USAGE_AVG (W)"),
    y=alt.Y("density:Q", title="Density"),
    color=alt.Color("Group:N", title="Host-hour group",
                    scale=alt.Scale(domain=["median mem util < 24", "median mem util >= 24"],
                                    range=["#4c78a8", "#e45756"])),
    tooltip=["Group:N"]
)

med_rule = alt.Chart(summary).mark_rule(size=3).encode(
    x=alt.X("median_power:Q"),
    color=alt.Color("Group:N"),
    tooltip=[alt.Tooltip("Group:N"),
             alt.Tooltip("median_power:Q", title="Median power (W)", format=".2f"),
             alt.Tooltip("ci_low:Q", title="95% CI low", format=".2f"),
             alt.Tooltip("ci_high:Q", title="95% CI high", format=".2f"),
             alt.Tooltip("n_host_hours:Q", title="N host-hours")]
)

ci_band = alt.Chart(summary).mark_rect(opacity=0.35, height=10).encode(
    x=alt.X("ci_low:Q"),
    x2=alt.X2("ci_high:Q"),
    color=alt.Color("Group:N")
)

txt = alt.Chart(annot).mark_text(align="left", baseline="top", fontSize=11, dx=5, dy=5).encode(
    x=alt.value(0), y=alt.value(0), text=alt.Text("label:N")
)

chart = alt.layer(density, ci_band, med_rule, txt).properties(
    width=650, height=320,
    title="Host-hour median GPU power: high vs. low host-hour median GPU memory utilization (cut at 24)"
).resolve_scale(color="shared")
