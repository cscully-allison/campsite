
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# @s.rate := RUNTIME_SECONDS / NODES_REQUESTED  (seconds per node)
# @e.high := MEDIAN(@s.rate) WHERE NODES_REQUESTED >= 16
# @e.low  := MEDIAN(@s.rate) WHERE NODES_REQUESTED  = 1
# Hypothesis: (@e.high - @e.low) < 0
# ---------------------------------------------------------------

d = df[["RUNTIME_SECONDS", "NODES_REQUESTED"]].copy()
d = d[(d["NODES_REQUESTED"] > 0) & d["RUNTIME_SECONDS"].notna()]
d["rate"] = d["RUNTIME_SECONDS"] / d["NODES_REQUESTED"]
d = d[np.isfinite(d["rate"])]

high = d[d["NODES_REQUESTED"] >= 16]["rate"].to_numpy()
low = d[d["NODES_REQUESTED"] == 1]["rate"].to_numpy()

med_high = float(np.median(high)) if high.size else np.nan
med_low = float(np.median(low)) if low.size else np.nan
diff = med_high - med_low

# Bootstrap CI for the difference of medians (numpy resampling)
rng = np.random.default_rng(0)
B = 1000
nh, nl = high.size, low.size
boot = np.empty(B)
for b in range(B):
    boot[b] = np.median(rng.choice(high, size=nh, replace=True)) - \
              np.median(rng.choice(low, size=nl, replace=True))
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

# ---------------- Panel A: distribution of rate by group -------------
d["group"] = np.where(d["NODES_REQUESTED"] >= 16, "high (>= 16 nodes)",
                      np.where(d["NODES_REQUESTED"] == 1, "low (= 1 node)", "other"))
plot_df = d[d["group"] != "other"].copy()
plot_df["log10_rate"] = np.log10(plot_df["rate"].clip(lower=1e-3))

hist = (
    alt.Chart(plot_df)
    .mark_bar(opacity=0.55)
    .encode(
        x=alt.X("log10_rate:Q", bin=alt.Bin(maxbins=60),
                title="log10( RUNTIME_SECONDS / NODES_REQUESTED )"),
        y=alt.Y("count():Q", stack=None, title="Number of jobs"),
        color=alt.Color("group:N", title="Group",
                        scale=alt.Scale(domain=["low (= 1 node)", "high (>= 16 nodes)"],
                                        range=["#4c78a8", "#e45756"])),
        tooltip=["group:N", alt.Tooltip("count():Q", title="jobs")],
    )
    .properties(width=460, height=230,
                title="Per-node runtime distribution: 1-node vs >=16-node jobs")
)

med_df = pd.DataFrame({
    "group": ["low (= 1 node)", "high (>= 16 nodes)"],
    "median_rate": [med_low, med_high],
})
med_df["log10_median"] = np.log10(med_df["median_rate"].clip(lower=1e-3))
med_df["label"] = med_df.apply(
    lambda r: f"median = {r['median_rate']:.1f} s/node", axis=1)

med_rules = (
    alt.Chart(med_df)
    .mark_rule(size=3)
    .encode(
        x="log10_median:Q",
        color=alt.Color("group:N",
                        scale=alt.Scale(domain=["low (= 1 node)", "high (>= 16 nodes)"],
                                        range=["#4c78a8", "#e45756"])),
        tooltip=["group:N", alt.Tooltip("median_rate:Q", title="median s/node", format=".2f")],
    )
)

med_text = (
    alt.Chart(med_df)
    .mark_text(dy=-6, align="left", dx=4, fontSize=11)
    .encode(x="log10_median:Q",
            y=alt.value(12),
            text="label:N",
            color=alt.Color("group:N",
                            scale=alt.Scale(domain=["low (= 1 node)", "high (>= 16 nodes)"],
                                            range=["#4c78a8", "#e45756"]), legend=None))
)

panel_a = hist + med_rules + med_text

# ---------------- Panel B: difference of medians + bootstrap CI ------
verdict = "SUPPORTED (difference < 0)" if ci_hi < 0 else (
    "NOT SUPPORTED (difference >= 0)" if ci_lo > 0 else
    ("point estimate < 0, CI spans 0" if diff < 0 else "point estimate >= 0, CI spans 0"))

diff_df = pd.DataFrame({
    "metric": ["median(high) - median(low)"],
    "diff": [diff],
    "ci_lo": [ci_lo],
    "ci_hi": [ci_hi],
    "verdict": [verdict],
})

bar = (
    alt.Chart(diff_df)
    .mark_bar(size=40)
    .encode(
        x=alt.X("diff:Q", title="Difference in median seconds per node (high - low)"),
        y=alt.Y("metric:N", title=None),
        color=alt.condition(alt.datum.diff < 0, alt.value("#54a24b"), alt.value("#e45756")),
        tooltip=[alt.Tooltip("diff:Q", format=".3f"),
                 alt.Tooltip("ci_lo:Q", title="95% CI low", format=".3f"),
                 alt.Tooltip("ci_hi:Q", title="95% CI high", format=".3f"),
                 "verdict:N"],
    )
)

err = (
    alt.Chart(diff_df)
    .mark_rule(size=2, color="black")
    .encode(x="ci_lo:Q", x2="ci_hi:Q", y="metric:N")
)

zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(
    color="black", strokeDash=[4, 4]).encode(x="z:Q")

lbl = (
    alt.Chart(diff_df)
    .mark_text(align="left", dx=6, fontSize=12)
    .encode(x="ci_hi:Q", y="metric:N",
            text=alt.Text("verdict:N"))
)

panel_b = (bar + err + zero + lbl).properties(
    width=460, height=110,
    title=f"Hypothesis test: (median high - median low) < 0  |  diff = {diff:.2f} s/node, "
          f"95% bootstrap CI [{ci_lo:.2f}, {ci_hi:.2f}]")

chart = alt.vconcat(panel_a, panel_b).resolve_scale(color="independent")
