
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

MU0 = 38.5
ALPHA = 0.01
HOST = "x3001c0s1b0n0"

# --- Data for the target host ---
x = df.loc[df["HOST"] == HOST, "GPU_TEMPERATURE_AVG"].dropna().to_numpy(dtype=float)
d_all = x - MU0

# --- Wilcoxon signed-rank test (two-sided, normal approximation w/ tie & zero handling) ---
d = d_all[d_all != 0]           # drop zeros (Wilcoxon convention)
n = d.size
absd = np.abs(d)
ranks = pd.Series(absd).rank(method="average").to_numpy()   # average ranks for ties

W_plus = ranks[d > 0].sum()
W_minus = ranks[d < 0].sum()
W = min(W_plus, W_minus)

mean_W = n * (n + 1) / 4.0
# tie correction
_, tie_counts = np.unique(absd, return_counts=True)
tie_term = (tie_counts ** 3 - tie_counts).sum()
var_W = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
se_W = np.sqrt(var_W)

# continuity-corrected z
z = (W_plus - mean_W)
z = (np.sign(z) * max(abs(z) - 0.5, 0.0)) / se_W

# two-sided p-value from the standard normal CDF (erf-based, no scipy)
from math import erf, sqrt
p_value = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))
p_value = min(1.0, p_value)

decision = "REJECT H0" if p_value < ALPHA else "FAIL TO REJECT H0"

median_obs = float(np.median(x))
median_dev = float(np.median(d_all))
n_zero = int((d_all == 0).sum())

# --- Histogram data of deviations ---
plot_df = pd.DataFrame({"deviation_C": d_all})

base = alt.Chart(plot_df)

hist = base.mark_bar(color="#4c78a8", opacity=0.85).encode(
    x=alt.X("deviation_C:Q",
            bin=alt.Bin(maxbins=80),
            title="GPU_TEMPERATURE_AVG − 38.5 °C (deviation from null median)"),
    y=alt.Y("count():Q", title="Number of samples"),
    tooltip=[alt.Tooltip("count():Q", title="samples"),
             alt.Tooltip("deviation_C:Q", bin=alt.Bin(maxbins=80), title="deviation bin (°C)")]
)

null_rule = alt.Chart(pd.DataFrame({"v": [0.0], "lbl": ["Null: 38.5 °C"]})).mark_rule(
    color="black", strokeDash=[6, 4], size=2
).encode(x="v:Q", tooltip=alt.Tooltip("lbl:N", title="reference"))

med_rule = alt.Chart(pd.DataFrame({"v": [median_dev], "lbl": [f"Observed median deviation = {median_dev:.2f} °C"]})).mark_rule(
    color="#e45756", size=2.5
).encode(x="v:Q", tooltip=alt.Tooltip("lbl:N", title="observed"))

med_txt = alt.Chart(pd.DataFrame({"v": [median_dev], "t": [f"median dev = {median_dev:+.2f} °C"]})).mark_text(
    color="#e45756", align="left", dx=6, dy=-6, baseline="top", fontWeight="bold"
).encode(x="v:Q", y=alt.value(0), text="t:N")

chart = (hist + null_rule + med_rule + med_txt).properties(
    width=760,
    height=380,
    title=alt.TitleParams(
        text=f"Wilcoxon signed-rank test: GPU_TEMPERATURE_AVG at HOST {HOST} vs {MU0} °C",
        subtitle=[
            f"n (nonzero deviations) = {n:,}   |   zeros dropped = {n_zero:,}   |   observed median = {median_obs:.2f} °C",
            f"W+ = {W_plus:,.1f}   W− = {W_minus:,.1f}   W = {W:,.1f}   z = {z:.3f}   two-sided p = {p_value:.3g}",
            f"Decision at α = {ALPHA}: {decision}"
        ],
        fontSize=15, subtitleFontSize=12, anchor="start"
    )
)
