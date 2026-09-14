
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.gam.api import GLMGam, BSplines
from scipy import stats as _st  # noqa: F401  (not used; chi2 computed via statsmodels distributions)

# ---------------------------------------------------------------
# 1. Sample the data (dataset is very large) and clean
# ---------------------------------------------------------------
cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]
d = df[cols].dropna()

rng = np.random.default_rng(0)
n_max = 20000
if len(d) > n_max:
    idx = rng.choice(len(d), size=n_max, replace=False)
    d = d.iloc[np.sort(idx)].reset_index(drop=True)
else:
    d = d.reset_index(drop=True)

x = d["GPU_UTILIZATION_AVG"].to_numpy(dtype=float)
y = d["GPU_POWER_USAGE_AVG"].to_numpy(dtype=float)

# ---------------------------------------------------------------
# 2. Linear model (null) vs. GAM / spline model (alternative)
# ---------------------------------------------------------------
X_lin = sm.add_constant(x.reshape(-1, 1))
lin_fit = sm.OLS(y, X_lin).fit()

# Penalized B-spline GAM (additive smooth of utilization)
bs = BSplines(x.reshape(-1, 1), df=[10], degree=[3])
gam_fit = GLMGam(y, exog=sm.add_constant(np.ones((len(x), 1))[:, :0] if False else np.ones((len(x), 1))),
                 smoother=bs, alpha=[1.0]).fit()

# Likelihood-ratio test: GAM vs linear
ll_lin = lin_fit.llf
ll_gam = gam_fit.model.loglike(gam_fit.params, scale=gam_fit.scale)
lr_stat = 2.0 * (ll_gam - ll_lin)
df_lin = lin_fit.df_model + 1
df_gam = float(np.trace(gam_fit.normalized_cov_params @ np.linalg.pinv(gam_fit.cov_params()))) if False else bs.dim_basis + 1
df_diff = max(df_gam - df_lin, 1)
p_value = float(sm.stats.stats.stats.chisqprob(lr_stat, df_diff)) if hasattr(sm.stats, "stats") else float(
    1.0 - __import__("scipy.stats", fromlist=["chi2"]).chi2.cdf(lr_stat, df_diff))

alpha = 0.01
verdict = "NONLINEAR (reject linearity)" if p_value < alpha else "No evidence of nonlinearity"

# ---------------------------------------------------------------
# 3. Prediction grid for both fits
# ---------------------------------------------------------------
grid = np.linspace(x.min(), x.max(), 200)
lin_pred = lin_fit.predict(sm.add_constant(grid.reshape(-1, 1)))

bs_grid = bs.transform(grid.reshape(-1, 1))
exog_grid = np.column_stack([np.ones(len(grid)), bs_grid])
gam_pred = exog_grid @ np.asarray(gam_fit.params)

pred = pd.concat([
    pd.DataFrame({"GPU_UTILIZATION_AVG": grid, "Predicted_Power": lin_pred, "Model": "Linear"}),
    pd.DataFrame({"GPU_UTILIZATION_AVG": grid, "Predicted_Power": gam_pred, "Model": "GAM spline"}),
], ignore_index=True)

# Binned observed means for reference
d["util_bin"] = (d["GPU_UTILIZATION_AVG"] // 2.5) * 2.5
binned = (d.groupby("util_bin", as_index=False)["GPU_POWER_USAGE_AVG"]
            .mean()
            .rename(columns={"util_bin": "GPU_UTILIZATION_AVG",
                             "GPU_POWER_USAGE_AVG": "Mean_Power"}))

# ---------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------
base_pts = alt.Chart(binned).mark_point(filled=True, opacity=0.6, color="#888888", size=45).encode(
    x=alt.X("GPU_UTILIZATION_AVG:Q", title="GPU Utilization Avg (%)"),
    y=alt.Y("Mean_Power:Q", title="GPU Power Usage Avg (W)"),
    tooltip=["GPU_UTILIZATION_AVG:Q", "Mean_Power:Q"],
)

lines = alt.Chart(pred).mark_line(size=3).encode(
    x=alt.X("GPU_UTILIZATION_AVG:Q"),
    y=alt.Y("Predicted_Power:Q"),
    color=alt.Color("Model:N", title="Model",
                    scale=alt.Scale(domain=["Linear", "GAM spline"],
                                    range=["#e45756", "#4c78a8"])),
    tooltip=["Model:N", "GPU_UTILIZATION_AVG:Q", "Predicted_Power:Q"],
)

label = alt.Chart(pd.DataFrame({
    "x": [x.min()],
    "y": [max(binned["Mean_Power"].max(), pred["Predicted_Power"].max())],
    "txt": [f"LR test (GAM vs linear): chi2 = {lr_stat:,.1f}, df = {df_diff:.0f}, "
            f"p = {p_value:.3g}  ->  {verdict} at alpha = 0.01"]
})).mark_text(align="left", baseline="bottom", dx=5, dy=-5, fontSize=12, fontWeight="bold").encode(
    x=alt.X("x:Q"), y=alt.Y("y:Q"), text=alt.Text("txt:N")
)

chart = (base_pts + lines + label).properties(
    width=650, height=400,
    title="Nonlinearity of GPU power vs. GPU utilization: penalized spline GAM vs. linear fit"
)
