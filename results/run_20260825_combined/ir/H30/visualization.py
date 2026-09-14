
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.contingency_tables import Table

alt.data_transformers.disable_max_rows()

# --- Robustly obtain month and state_simple columns -------------------------
work = pd.DataFrame(index=df.index)

if "month" in df.columns:
    month_vals = df["month"]
elif "submit_time" in df.columns:
    month_vals = pd.to_datetime(df["submit_time"], errors="coerce", utc=True).dt.month
else:
    raise KeyError("No month or submit_time column available")

work["month"] = pd.to_numeric(pd.Series(np.asarray(month_vals), index=df.index),
                              errors="coerce")
work["state_simple"] = pd.Series(np.asarray(df["state_simple"]), index=df.index).astype(str)

work = work.dropna(subset=["month", "state_simple"])
work["month"] = work["month"].astype(int)

# --- Contingency table: month x state_simple --------------------------------
ct = pd.crosstab(work["month"], work["state_simple"])
ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]

# --- Chi-square test of independence (statsmodels) --------------------------
res = Table(ct.values).test_nominal_association()
p_value = float(res.pvalue)
chi2 = float(res.statistic)
dof = int(res.df)

expected = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / ct.values.sum()
std_resid = (ct.values - expected) / np.sqrt(expected)

# --- Long form for plotting -------------------------------------------------
long = []
row_tot = ct.sum(axis=1)
for i, m in enumerate(ct.index):
    for j, s in enumerate(ct.columns):
        long.append({
            "month": int(m),
            "state_simple": str(s),
            "n_jobs": int(ct.values[i, j]),
            "observed_share": ct.values[i, j] / row_tot.iloc[i],
            "expected_share": expected[i, j] / row_tot.iloc[i],
            "std_residual": float(std_resid[i, j]),
        })
long = pd.DataFrame(long)

overall = (ct.sum(axis=0) / ct.values.sum()).rename("overall_share").reset_index()
overall.columns = ["state_simple", "overall_share"]
long = long.merge(overall, on="state_simple", how="left")

lim = float(np.nanmax(np.abs(long["std_residual"]))) if len(long) else 1.0

# --- Panel 1: standardized residual heatmap ---------------------------------
heat = alt.Chart(long).mark_rect().encode(
    x=alt.X("month:O", title="Month (submission)"),
    y=alt.Y("state_simple:N", title="Job state"),
    color=alt.Color("std_residual:Q",
                    title="Std. Pearson residual",
                    scale=alt.Scale(scheme="redblue", domain=[-lim, lim], reverse=True)),
    tooltip=[alt.Tooltip("month:O"), alt.Tooltip("state_simple:N"),
             alt.Tooltip("n_jobs:Q", format=","),
             alt.Tooltip("observed_share:Q", format=".3f", title="observed share"),
             alt.Tooltip("expected_share:Q", format=".3f", title="expected share"),
             alt.Tooltip("std_residual:Q", format=".2f")],
).properties(width=480, height=200,
             title="Deviation from independence: month x state_simple")

labels = alt.Chart(long).mark_text(fontSize=9).encode(
    x=alt.X("month:O"), y=alt.Y("state_simple:N"),
    text=alt.Text("std_residual:Q", format=".1f"),
    color=alt.condition("abs(datum.std_residual) > " + str(0.6 * lim),
                        alt.value("white"), alt.value("black")),
)

panel1 = heat + labels

# --- Panel 2: observed monthly state composition vs overall baseline --------
comp = alt.Chart(long).mark_line(point=True).encode(
    x=alt.X("month:O", title="Month (submission)"),
    y=alt.Y("observed_share:Q", title="Share of jobs within month",
            axis=alt.Axis(format="%")),
    color=alt.Color("state_simple:N", title="Job state"),
    tooltip=[alt.Tooltip("month:O"), alt.Tooltip("state_simple:N"),
             alt.Tooltip("observed_share:Q", format=".3f"),
             alt.Tooltip("n_jobs:Q", format=",")],
).properties(width=480, height=200,
             title="Observed state mix by month (dashed = pooled expectation)")

base = alt.Chart(long).mark_rule(strokeDash=[4, 3], opacity=0.6).encode(
    y=alt.Y("overall_share:Q"),
    color=alt.Color("state_simple:N"),
)

panel2 = comp + base

# --- Panel 3: test verdict --------------------------------------------------
verdict = "SUPPORTED" if p_value < 0.01 else "NOT SUPPORTED"
summary = pd.DataFrame([{
    "label": (f"Chi-square test of independence (month x state_simple):  "
              f"chi2 = {chi2:,.1f},  df = {dof},  "
              f"p = {p_value:.3g}   |   H: p < 0.01 -> {verdict}")
}])
panel3 = alt.Chart(summary).mark_text(align="left", fontSize=12,
                                      fontWeight="bold", dx=5).encode(
    x=alt.value(0), y=alt.value(10), text=alt.Text("label:N"),
).properties(width=480, height=30)

chart = alt.vconcat(panel3, panel1, panel2).resolve_scale(
    color="independent"
).properties(
    title="Is job-state composition independent of submission month?"
)
