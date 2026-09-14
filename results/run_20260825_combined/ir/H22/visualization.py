
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# ---------------------------------------------------------------
# 0. Work on a manageable sample of the (very large) telemetry table
# ---------------------------------------------------------------
cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]
d = df[cols].dropna()

N_SAMPLE = 200000
if len(d) > N_SAMPLE:
    d = d.sample(N_SAMPLE, random_state=0)

x = d["GPU_UTILIZATION_AVG"].to_numpy(dtype=float)
y = d["GPU_POWER_USAGE_AVG"].to_numpy(dtype=float)
n = len(d)

# ---------------------------------------------------------------
# 1. Spearman correlation = Pearson correlation of ranks.
#    Significance obtained via an OLS regression on the ranks
#    (statsmodels); the t-test on the slope of standardized ranks
#    is exactly the Spearman significance test.
# ---------------------------------------------------------------
rx = pd.Series(x).rank().to_numpy()
ry = pd.Series(y).rank().to_numpy()

rho_spearman = float(np.corrcoef(rx, ry)[0, 1])
rho_pearson = float(np.corrcoef(x, y)[0, 1])

rx_z = (rx - rx.mean()) / rx.std(ddof=1)
ry_z = (ry - ry.mean()) / ry.std(ddof=1)
ols_res = sm.OLS(ry_z, sm.add_constant(rx_z)).fit()
p_value = float(ols_res.pvalues[1])

sig = bool(p_value < 0.01)
positive = bool(rho_spearman > 0)
supported = sig and positive

# ---------------------------------------------------------------
# 2. Binned joint distribution (heatmap) of utilization vs power
# ---------------------------------------------------------------
util_edges = np.linspace(0, 100, 26)          # 4-percentage-point bins
pw_max = float(np.nanmax(y))
pw_edges = np.linspace(0, pw_max, 41)

util_idx = np.clip(np.digitize(x, util_edges) - 1, 0, len(util_edges) - 2)
pw_idx = np.clip(np.digitize(y, pw_edges) - 1, 0, len(pw_edges) - 2)

heat = pd.DataFrame({
    "util_bin_lo": util_edges[util_idx],
    "util_bin_hi": util_edges[util_idx + 1],
    "power_bin_lo": pw_edges[pw_idx],
    "power_bin_hi": pw_edges[pw_idx + 1],
})
heat = heat.groupby(
    ["util_bin_lo", "util_bin_hi", "power_bin_lo", "power_bin_hi"], as_index=False
).size().rename(columns={"size": "count"})
heat["log_count"] = np.log10(heat["count"])

# ---------------------------------------------------------------
# 3. Median power per utilization bin (monotonic trend line)
# ---------------------------------------------------------------
trend = pd.DataFrame({
    "util_center": (util_edges[util_idx] + util_edges[util_idx + 1]) / 2.0,
    "power": y,
})
trend = trend.groupby("util_center", as_index=False).agg(
    median_power=("power", "median"),
    q25_power=("power", lambda s: s.quantile(0.25)),
    q75_power=("power", lambda s: s.quantile(0.75)),
    n_obs=("power", "size"),
)

# ---------------------------------------------------------------
# 4. Chart layers
# ---------------------------------------------------------------
base_w, base_h = 520, 380

heat_layer = alt.Chart(heat).mark_rect().encode(
    x=alt.X("util_bin_lo:Q", title="GPU_UTILIZATION_AVG (%)",
            scale=alt.Scale(domain=[0, 100], nice=False)),
    x2="util_bin_hi:Q",
    y=alt.Y("power_bin_lo:Q", title="GPU_POWER_USAGE_AVG (W)",
            scale=alt.Scale(domain=[0, pw_max], nice=False)),
    y2="power_bin_hi:Q",
    color=alt.Color("log_count:Q", title="log10(count)",
                    scale=alt.Scale(scheme="viridis")),
    tooltip=[
        alt.Tooltip("util_bin_lo:Q", title="util from"),
        alt.Tooltip("util_bin_hi:Q", title="util to"),
        alt.Tooltip("power_bin_lo:Q", title="power from"),
        alt.Tooltip("power_bin_hi:Q", title="power to"),
        alt.Tooltip("count:Q", title="samples"),
    ],
)

iqr_layer = alt.Chart(trend).mark_area(opacity=0.25, color="white").encode(
    x=alt.X("util_center:Q"),
    y=alt.Y("q25_power:Q"),
    y2=alt.Y2("q75_power:Q"),
)

median_layer = alt.Chart(trend).mark_line(color="red", strokeWidth=2.5).encode(
    x="util_center:Q",
    y="median_power:Q",
    tooltip=[
        alt.Tooltip("util_center:Q", title="util bin center"),
        alt.Tooltip("median_power:Q", title="median power (W)", format=".1f"),
        alt.Tooltip("n_obs:Q", title="samples"),
    ],
)

median_pts = alt.Chart(trend).mark_point(
    color="red", filled=True, size=45
).encode(x="util_center:Q", y="median_power:Q")

joint = alt.layer(heat_layer, iqr_layer, median_layer, median_pts).properties(
    width=base_w, height=base_h,
    title="Joint distribution: GPU utilization vs. GPU power draw (red = median power per bin)"
)

# ---------------------------------------------------------------
# 5. Test-result panel
# ---------------------------------------------------------------
p_txt = "< 1e-300" if p_value == 0.0 else f"{p_value:.3g}"
stats_rows = pd.DataFrame({
    "label": [
        "Spearman rho (CORR of ranks)",
        "Pearson rho",
        "Spearman test p-value",
        "Significant at alpha = 0.01?",
        "rho > 0 (positive)?",
        "Hypothesis supported?",
        "n (sampled rows)",
    ],
    "value": [
        f"{rho_spearman:.4f}",
        f"{rho_pearson:.4f}",
        p_txt,
        "YES" if sig else "NO",
        "YES" if positive else "NO",
        "YES" if supported else "NO",
        f"{n:,}",
    ],
})
stats_rows["row"] = np.arange(len(stats_rows))
stats_rows["flag"] = ["neutral"] * 3 + [
    "pass" if sig else "fail",
    "pass" if positive else "fail",
    "pass" if supported else "fail",
    "neutral",
]

label_txt = alt.Chart(stats_rows).mark_text(align="left", fontSize=12).encode(
    y=alt.Y("row:O", axis=None),
    text="label:N",
    x=alt.value(0),
)
value_txt = alt.Chart(stats_rows).mark_text(
    align="left", fontSize=12, fontWeight="bold"
).encode(
    y=alt.Y("row:O", axis=None),
    text="value:N",
    x=alt.value(230),
    color=alt.Color("flag:N",
                    scale=alt.Scale(domain=["neutral", "pass", "fail"],
                                    range=["#333333", "#1a7f37", "#b3261e"]),
                    legend=None),
)

panel = alt.layer(label_txt, value_txt).properties(
    width=330, height=base_h,
    title="Spearman test of @e.rho with @p.sig (p < 0.01)"
)

chart = alt.hconcat(joint, panel).resolve_scale(color="independent").properties(
    title="Hypothesis: CORR(GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG) > 0, significant at p < 0.01"
)
