
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.contingency_tables import Table

# --- Build a clean working frame, deriving `month` from submit_time if needed ---
work = pd.DataFrame()
work["state_simple"] = df["state_simple"].astype(str)

if "month" in df.columns:
    month_vals = df["month"]
    # dictionary/pyarrow dtypes -> plain numeric
    try:
        month_vals = month_vals.astype("int64")
    except Exception:
        month_vals = pd.to_numeric(pd.Series(np.asarray(month_vals)), errors="coerce")
else:
    month_vals = pd.to_datetime(df["submit_time"], errors="coerce", utc=True).dt.month

work["month"] = np.asarray(month_vals)
work = work.dropna(subset=["month", "state_simple"])
work["month"] = work["month"].astype(int)

# --- Contingency table: months x states ---
ct = pd.crosstab(work["month"], work["state_simple"])
ct = ct.sort_index()

# --- Chi-square test (statsmodels) ---
tbl = Table(ct.values)
res = tbl.test_nominal_association()
chi2_stat = float(res.statistic)
dof = int(res.df)
pval = float(res.pvalue)

# Expected counts under a stationary (month-invariant) state distribution
expected = pd.DataFrame(tbl.fittedvalues, index=ct.index, columns=ct.columns)

# Standardized Pearson residuals
resid = (ct - expected) / np.sqrt(expected)

long = resid.reset_index().melt(id_vars="month", var_name="state_simple",
                                value_name="std_residual")
obs_long = ct.reset_index().melt(id_vars="month", var_name="state_simple",
                                 value_name="observed")
exp_long = expected.reset_index().melt(id_vars="month", var_name="state_simple",
                                       value_name="expected")
plot_df = long.merge(obs_long, on=["month", "state_simple"]).merge(
    exp_long, on=["month", "state_simple"])
plot_df["month"] = plot_df["month"].astype(int)
plot_df["expected"] = plot_df["expected"].round(1)
plot_df["std_residual_label"] = plot_df["std_residual"].round(1)

decision = "REJECT stationarity" if pval < 0.01 else "FAIL TO REJECT stationarity"
p_txt = "p < 1e-300" if pval == 0 else f"p = {pval:.3g}"

lim = float(np.nanmax(np.abs(plot_df["std_residual"])))

base = alt.Chart(plot_df)

heat = base.mark_rect().encode(
    x=alt.X("month:O", title="Month (2025)"),
    y=alt.Y("state_simple:N", title="Job state (state_simple)"),
    color=alt.Color("std_residual:Q",
                    title="Std. Pearson residual",
                    scale=alt.Scale(scheme="redblue", domain=[-lim, lim], reverse=True)),
    tooltip=["month:O", "state_simple:N", "observed:Q", "expected:Q",
             alt.Tooltip("std_residual:Q", format=".2f")]
)

labels = base.mark_text(fontSize=9).encode(
    x=alt.X("month:O"),
    y=alt.Y("state_simple:N"),
    text=alt.Text("std_residual_label:Q", format=".1f"),
    color=alt.condition("abs(datum.std_residual) > " + str(lim * 0.55),
                        alt.value("white"), alt.value("black"))
)

chart = (heat + labels).properties(
    width=520,
    height=240,
    title=alt.TitleParams(
        text="Monthly job-state composition vs. a stationary state distribution",
        subtitle=[
            f"Chi-square = {chi2_stat:,.0f}, df = {dof}, {p_txt}  ->  {decision} at alpha = 0.01",
            "Cells: (observed - expected)/sqrt(expected); expected = month total x overall state proportion"
        ]
    )
)
