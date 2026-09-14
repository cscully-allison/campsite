
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.descriptivestats import sign_test

alt.data_transformers.disable_max_rows()

THRESH_UTIL = 98.5
REF_POWER = 221.9125

d = df[["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]].dropna()
high = d.loc[d["GPU_UTILIZATION_AVG"] >= THRESH_UTIL, "GPU_POWER_USAGE_AVG"].to_numpy()
low = d.loc[d["GPU_UTILIZATION_AVG"] < THRESH_UTIL, "GPU_POWER_USAGE_AVG"].to_numpy()

# --- Observed medians -------------------------------------------------------
med_high = float(np.median(high))
med_low = float(np.median(low))

# --- Sign test: is the median of the high-utilization group > REF_POWER? ----
stat, pval = sign_test(high, mu0=REF_POWER)

# --- Bootstrap CI for the median of the high-utilization group --------------
rng = np.random.default_rng(0)
n_boot = 1000
sample = high if high.size <= 200000 else rng.choice(high, 200000, replace=False)
boot_meds = np.array([np.median(rng.choice(sample, sample.size, replace=True))
                      for _ in range(n_boot)])
ci_lo, ci_hi = np.percentile(boot_meds, [2.5, 97.5])

summary = pd.DataFrame({
    "Group": [f"GPU_UTILIZATION_AVG >= {THRESH_UTIL}", f"GPU_UTILIZATION_AVG < {THRESH_UTIL}"],
    "median_power": [med_high, med_low],
    "ci_lo": [ci_lo, np.nan],
    "ci_hi": [ci_hi, np.nan],
    "n": [int(high.size), int(low.size)],
})
summary["label"] = summary["median_power"].round(2).astype(str) + " W (n=" + summary["n"].astype(str) + ")"

# --- Distributions (histogram of power by group) ----------------------------
bins = np.linspace(0, float(d["GPU_POWER_USAGE_AVG"].max()), 81)
hist_rows = []
for name, arr in [(summary["Group"][0], high), (summary["Group"][1], low)]:
    counts, edges = np.histogram(arr, bins=bins)
    hist_rows.append(pd.DataFrame({
        "Group": name,
        "bin_start": edges[:-1],
        "bin_end": edges[1:],
        "frac": counts / max(counts.sum(), 1),
    }))
hist = pd.concat(hist_rows, ignore_index=True)

base_color = alt.Color("Group:N", title="Utilization group",
                       scale=alt.Scale(range=["#1f77b4", "#bbbbbb"]),
                       legend=alt.Legend(orient="top"))

hist_chart = alt.Chart(hist).mark_bar(opacity=0.6).encode(
    x=alt.X("bin_start:Q", title="GPU_POWER_USAGE_AVG (watts)"),
    x2="bin_end:Q",
    y=alt.Y("frac:Q", title="Fraction of readings in group", stack=None),
    color=base_color,
    tooltip=["Group:N", "bin_start:Q", "bin_end:Q", alt.Tooltip("frac:Q", format=".3f")],
)

ref_rule = alt.Chart(pd.DataFrame({"x": [REF_POWER]})).mark_rule(
    color="red", strokeDash=[6, 4], size=2
).encode(x="x:Q")

ref_text = alt.Chart(pd.DataFrame({"x": [REF_POWER], "y": [hist["frac"].max()],
                                   "t": [f"reference {REF_POWER} W"]})).mark_text(
    align="left", dx=5, color="red"
).encode(x="x:Q", y="y:Q", text="t:N")

median_rules = alt.Chart(summary).mark_rule(size=3).encode(
    x="median_power:Q", color=base_color,
    tooltip=["Group:N", alt.Tooltip("median_power:Q", format=".2f"),
             alt.Tooltip("ci_lo:Q", format=".2f"), alt.Tooltip("ci_hi:Q", format=".2f")],
)

top = (hist_chart + ref_rule + ref_text + median_rules).properties(
    width=650, height=250,
    title="Distribution of GPU power by utilization group (medians as vertical rules)"
)

# --- Bottom panel: medians with bootstrap CI --------------------------------
pts = alt.Chart(summary).mark_point(filled=True, size=140).encode(
    x=alt.X("median_power:Q", title="Median GPU_POWER_USAGE_AVG (watts)"),
    y=alt.Y("Group:N", title=None),
    color=base_color,
    tooltip=["Group:N", alt.Tooltip("median_power:Q", format=".2f"),
             alt.Tooltip("ci_lo:Q", format=".2f"), alt.Tooltip("ci_hi:Q", format=".2f"), "n:Q"],
)
errs = alt.Chart(summary).mark_rule(size=3).encode(
    x="ci_lo:Q", x2="ci_hi:Q", y="Group:N", color=base_color
)
labels = alt.Chart(summary).mark_text(align="left", dx=10, fontSize=11).encode(
    x="median_power:Q", y="Group:N", text="label:N"
)

verdict = ("SUPPORTED" if (med_high > REF_POWER and ci_lo > REF_POWER and pval < 0.05)
           else "NOT SUPPORTED")
note = pd.DataFrame({"t": [f"High-util median = {med_high:.2f} W, 95% bootstrap CI "
                           f"[{ci_lo:.2f}, {ci_hi:.2f}]; sign test vs {REF_POWER} W p = {pval:.3g} "
                           f"-> hypothesis {verdict}"]})
note_chart = alt.Chart(note).mark_text(align="left", fontSize=12, dx=0).encode(
    x=alt.value(5), y=alt.value(10), text="t:N"
).properties(width=650, height=30)

bottom = (errs + pts + labels + ref_rule).properties(
    width=650, height=110, title="Median power with 95% bootstrap CI vs. reference threshold"
)

chart = alt.vconcat(top, bottom, note_chart).properties(
    title="Do readings with GPU_UTILIZATION_AVG >= 98.5 have median power > 221.9125 W?"
)
