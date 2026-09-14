
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
from patsy import dmatrix  # noqa: F401  (available with statsmodels)

# ---------------------------------------------------------------
# Hypothesis:
#   p_value( GAM([GPU_UTILIZATION_AVG] -> [GPU_POWER_USAGE_AVG]) ) < 0.01
#
# A GAM is approximated with a penalized-style spline basis (natural
# cubic regression splines) fit via statsmodels OLS. The p-value for the
# hypothesis is the joint F-test that ALL spline coefficients on
# GPU_UTILIZATION_AVG are zero (i.e. the smooth term has no effect).
# ---------------------------------------------------------------

alt.data_transformers.disable_max_rows()

cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]
d = df[cols].dropna()

# Sample for tractability (deterministic)
N_MAX = 200_000
if len(d) > N_MAX:
    d = d.sample(N_MAX, random_state=0)

x = d["GPU_UTILIZATION_AVG"].to_numpy(dtype=float)
y = d["GPU_POWER_USAGE_AVG"].to_numpy(dtype=float)

# --- Spline basis (natural cubic spline, df=6) on the predictor -------------
knots = np.quantile(x, np.linspace(0, 1, 8)[1:-1])
boundary = (x.min(), x.max())


def ns_basis(v, knots, boundary):
    """Natural cubic spline basis (truncated power, orthogonalized)."""
    all_k = np.concatenate([[boundary[0]], knots, [boundary[1]]])
    K = len(all_k)

    def d_k(v, k_idx):
        num = np.clip(v - all_k[k_idx], 0, None) ** 3 - np.clip(v - all_k[K - 1], 0, None) ** 3
        return num / (all_k[K - 1] - all_k[k_idx])

    cols = [v]
    for j in range(K - 2):
        cols.append(d_k(v, j) - d_k(v, K - 2))
    B = np.column_stack(cols)
    # standardize columns for numerical stability
    B = (B - B.mean(axis=0)) / np.where(B.std(axis=0) == 0, 1, B.std(axis=0))
    return B


B = ns_basis(x, knots, boundary)
X = sm.add_constant(B)
model = sm.OLS(y, X).fit()

# Joint F-test: all smooth-term coefficients == 0
R = np.zeros((B.shape[1], X.shape[1]))
for i in range(B.shape[1]):
    R[i, i + 1] = 1.0
ftest = model.f_test(R)
p_value = float(np.ravel(ftest.pvalue)[0])
threshold = 0.01
supported = p_value < threshold

# --- Fitted smooth curve with 95% CI ---------------------------------------
grid = np.linspace(boundary[0], boundary[1], 200)
Bg = ns_basis(grid, knots, boundary)
# use same standardization as training basis
all_k = np.concatenate([[boundary[0]], knots, [boundary[1]]])


def ns_basis_raw(v):
    K = len(all_k)

    def d_k(v, k_idx):
        num = np.clip(v - all_k[k_idx], 0, None) ** 3 - np.clip(v - all_k[K - 1], 0, None) ** 3
        return num / (all_k[K - 1] - all_k[k_idx])

    cols = [v]
    for j in range(K - 2):
        cols.append(d_k(v, j) - d_k(v, K - 2))
    return np.column_stack(cols)


Braw_train = ns_basis_raw(x)
mu, sd = Braw_train.mean(axis=0), Braw_train.std(axis=0)
sd = np.where(sd == 0, 1, sd)
Bg = (ns_basis_raw(grid) - mu) / sd
Xg = sm.add_constant(Bg, has_constant="add")
pred = model.get_prediction(Xg).summary_frame(alpha=0.05)

fit_df = pd.DataFrame({
    "GPU_UTILIZATION_AVG": grid,
    "fit": pred["mean"].to_numpy(),
    "lo": pred["mean_ci_lower"].to_numpy(),
    "hi": pred["mean_ci_upper"].to_numpy(),
})

# --- Empirical binned means (observed relationship) -------------------------
d = d.copy()
d["util_bin"] = np.clip((d["GPU_UTILIZATION_AVG"] // 2.5) * 2.5, 0, 100)
binned = (
    d.groupby("util_bin")["GPU_POWER_USAGE_AVG"]
    .agg(mean_power="mean", n="size")
    .reset_index()
    .rename(columns={"util_bin": "GPU_UTILIZATION_AVG"})
)

# --- Chart -----------------------------------------------------------------
band = alt.Chart(fit_df).mark_area(opacity=0.3, color="#4c78a8").encode(
    x=alt.X("GPU_UTILIZATION_AVG:Q", title="GPU utilization avg (%)"),
    y=alt.Y("lo:Q", title="GPU power usage avg (W)"),
    y2="hi:Q",
)

line = alt.Chart(fit_df).mark_line(color="#4c78a8", size=3).encode(
    x="GPU_UTILIZATION_AVG:Q",
    y="fit:Q",
    tooltip=[
        alt.Tooltip("GPU_UTILIZATION_AVG:Q", format=".1f"),
        alt.Tooltip("fit:Q", title="GAM fit (W)", format=".1f"),
        alt.Tooltip("lo:Q", title="CI low", format=".1f"),
        alt.Tooltip("hi:Q", title="CI high", format=".1f"),
    ],
)

pts = alt.Chart(binned).mark_point(color="black", filled=True, opacity=0.7).encode(
    x="GPU_UTILIZATION_AVG:Q",
    y=alt.Y("mean_power:Q", title="GPU power usage avg (W)"),
    size=alt.Size("n:Q", title="samples in bin", scale=alt.Scale(range=[10, 200])),
    tooltip=[
        alt.Tooltip("GPU_UTILIZATION_AVG:Q", title="util bin", format=".1f"),
        alt.Tooltip("mean_power:Q", title="mean power (W)", format=".1f"),
        alt.Tooltip("n:Q", title="n"),
    ],
)

# Flat null reference (no effect of utilization)
null_df = pd.DataFrame({"null_mean": [float(np.mean(y))]})
null_rule = alt.Chart(null_df).mark_rule(
    color="firebrick", strokeDash=[6, 4]
).encode(y="null_mean:Q")

label_df = pd.DataFrame({
    "x": [2.0],
    "y": [float(max(fit_df["hi"].max(), binned["mean_power"].max())) * 1.02],
    "label": [
        "GAM smooth of GPU_POWER_USAGE_AVG on GPU_UTILIZATION_AVG   |   "
        f"joint F-test p = {p_value:.3g}  (threshold {threshold})   ->   "
        f"HYPOTHESIS {'SUPPORTED' if supported else 'NOT SUPPORTED'}   |   "
        f"n = {len(d):,}, spline df = {B.shape[1]}, R² = {model.rsquared:.3f}"
    ],
})
label = alt.Chart(label_df).mark_text(
    align="left", baseline="bottom", fontSize=12, fontWeight="bold",
    color="green" if supported else "firebrick",
).encode(x="x:Q", y="y:Q", text="label:N")

chart = (band + line + pts + null_rule + label).properties(
    width=760,
    height=420,
    title="Does GPU utilization have a significant non-linear (GAM) effect on GPU power usage?",
).configure_axis(grid=True)
