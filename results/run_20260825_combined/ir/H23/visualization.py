
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.weightstats import ztest

alt.data_transformers.disable_max_rows()

# ---- Build host x hour cells -------------------------------------------------
d = df[["HOST", "TIMESTAMP", "GPU_POWER_USAGE_AVG", "GPU_MEMORY_UTILIZATION_AVG"]].copy()
d["TIMESTAMP"] = pd.to_datetime(d["TIMESTAMP"], errors="coerce")
d = d.dropna(subset=["TIMESTAMP", "GPU_POWER_USAGE_AVG", "GPU_MEMORY_UTILIZATION_AVG"])
d["HOUR"] = d["TIMESTAMP"].dt.floor("h")

cells = (
    d.groupby(["HOST", "HOUR"], as_index=False)
     .agg(power_median=("GPU_POWER_USAGE_AVG", "median"),
          mem_median=("GPU_MEMORY_UTILIZATION_AVG", "median"),
          n_samples=("GPU_POWER_USAGE_AVG", "size"))
)

cells["Memory Group"] = np.where(cells["mem_median"] >= 24,
                                 "High memory (median MEM >= 24)",
                                 "Low memory (median MEM < 24)")

high = cells.loc[cells["Memory Group"].str.startswith("High"), "power_median"].to_numpy()
low = cells.loc[cells["Memory Group"].str.startswith("Low"), "power_median"].to_numpy()

med_high = float(np.median(high)) if len(high) else np.nan
med_low = float(np.median(low)) if len(low) else np.nan
diff = med_high - med_low

# Test on ranks (rank-based two-sample test, equivalent in spirit to Mann-Whitney)
if len(high) > 1 and len(low) > 1:
    allvals = np.concatenate([high, low])
    ranks = pd.Series(allvals).rank().to_numpy()
    r_high = ranks[: len(high)]
    r_low = ranks[len(high):]
    stat, pval = ztest(r_high, r_low)
else:
    stat, pval = np.nan, np.nan

# ---- Summary layer data ------------------------------------------------------
med_df = pd.DataFrame({
    "Memory Group": ["High memory (median MEM >= 24)", "Low memory (median MEM < 24)"],
    "median_power": [med_high, med_low],
    "n_cells": [len(high), len(low)],
})

label = (
    "median(high) = {:.1f} W   |   median(low) = {:.1f} W   |   "
    "difference = {:+.1f} W   |   rank-test p = {:.3g}   ->   hypothesis (diff > 0) {}"
).format(
    med_high, med_low, diff, pval,
    "SUPPORTED" if diff > 0 else "NOT SUPPORTED",
)
label_df = pd.DataFrame({"text": [label]})

# ---- Chart -------------------------------------------------------------------
base = alt.Chart(cells)

hist = base.mark_bar(opacity=0.75).encode(
    x=alt.X("power_median:Q",
            bin=alt.Bin(maxbins=60),
            title="Host-hour median GPU power usage (W)"),
    y=alt.Y("count():Q", stack=None, title="Number of host-hour cells"),
    color=alt.Color("Memory Group:N",
                    scale=alt.Scale(range=["#d62728", "#1f77b4"]),
                    title="Cell memory-utilization group"),
    tooltip=[alt.Tooltip("Memory Group:N"),
             alt.Tooltip("count():Q", title="cells"),
             alt.Tooltip("mean(power_median):Q", title="mean power (W)", format=".1f")],
)

med_rules = alt.Chart(med_df).mark_rule(size=3).encode(
    x=alt.X("median_power:Q"),
    color=alt.Color("Memory Group:N"),
    tooltip=[alt.Tooltip("Memory Group:N"),
             alt.Tooltip("median_power:Q", title="group median power (W)", format=".2f"),
             alt.Tooltip("n_cells:Q", title="# host-hour cells")],
)

med_text = alt.Chart(med_df).mark_text(dy=-6, fontSize=11, fontWeight="bold").encode(
    x=alt.X("median_power:Q"),
    y=alt.value(10),
    text=alt.Text("median_power:Q", format=".1f"),
    color=alt.Color("Memory Group:N"),
)

caption = alt.Chart(label_df).mark_text(
    align="left", fontSize=12, fontWeight="bold", color="black"
).encode(
    x=alt.value(5),
    y=alt.value(5),
    text=alt.Text("text:N"),
)

chart = (
    alt.layer(hist, med_rules, med_text, caption)
    .properties(
        width=760,
        height=340,
        title="Do host-hour cells with high GPU memory utilization draw more power? "
              "(MEDIAN of host-hour median power, high vs low memory)",
    )
    .resolve_scale(color="shared")
)
