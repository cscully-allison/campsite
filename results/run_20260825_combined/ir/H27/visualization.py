
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Build the daily job-count series: COUNT(*) BY EACH(QUEUED_DATE_ID) ----
daily = (
    df.groupby("QUEUED_DATE_ID")
      .size()
      .reset_index(name="job_count")
      .sort_values("QUEUED_DATE_ID")
      .reset_index(drop=True)
)

# Parse the yyyymmdd integer date id into a real date for plotting
daily["QUEUED_DATE"] = pd.to_datetime(daily["QUEUED_DATE_ID"].astype(int).astype(str), format="%Y%m%d")

# ---- Test statistic: index of dispersion  VARIANCE / AVG ----
mean_count = daily["job_count"].mean()
var_count = daily["job_count"].var(ddof=1)
dispersion = var_count / mean_count
threshold = 5.0

n = len(daily)

# Bootstrap CI for the dispersion index (resample days with replacement)
rng = np.random.default_rng(0)
vals = daily["job_count"].to_numpy()
boot = np.empty(2000)
for i in range(2000):
    s = rng.choice(vals, size=n, replace=True)
    boot[i] = s.var(ddof=1) / s.mean()
lo, hi = np.percentile(boot, [2.5, 97.5])

daily["Mean daily jobs"] = mean_count
daily["Dispersion index"] = dispersion
daily["Dispersion CI low"] = lo
daily["Dispersion CI high"] = hi
daily["Date"] = daily["QUEUED_DATE"]
daily["Daily job count"] = daily["job_count"]

# ================= Panel 1: the daily job-count series =================
series = alt.Chart(daily).mark_line(color="#4c78a8", strokeWidth=1).encode(
    x=alt.X("Date:T", title="Queued date"),
    y=alt.Y("Daily job count:Q", title="Jobs queued per day"),
    tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Daily job count:Q")]
)

pts = alt.Chart(daily).mark_point(color="#4c78a8", size=12, filled=True, opacity=0.5).encode(
    x="Date:T",
    y="Daily job count:Q",
    tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Daily job count:Q")]
)

mean_rule = alt.Chart(daily).mark_rule(color="firebrick", strokeDash=[6, 4]).encode(
    y=alt.Y("Mean daily jobs:Q")
)

mean_label = alt.Chart(
    pd.DataFrame({"Date": [daily["Date"].min()],
                  "Mean daily jobs": [mean_count],
                  "label": [f"mean = {mean_count:,.0f} jobs/day   (Poisson would imply variance ≈ mean)"]})
).mark_text(align="left", dy=-8, color="firebrick", fontSize=11).encode(
    x="Date:T", y="Mean daily jobs:Q", text="label:N"
)

panel1 = (series + pts + mean_rule + mean_label).properties(
    width=680, height=220,
    title="Daily queued-job counts, COUNT(*) BY EACH(QUEUED_DATE_ID)"
)

# ================= Panel 2: dispersion index vs. threshold of 5 =================
stat_df = pd.DataFrame({
    "Statistic": ["Variance / Mean (index of dispersion)"],
    "Value": [dispersion],
    "CI low": [lo],
    "CI high": [hi],
    "Threshold": [threshold],
    "Verdict": ["SUPPORTED (> 5)" if dispersion > threshold else "NOT SUPPORTED (<= 5)"]
})

bar = alt.Chart(stat_df).mark_bar(size=40).encode(
    x=alt.X("Value:Q",
            scale=alt.Scale(type="log"),
            title="Variance / Mean of daily job counts (log scale)"),
    y=alt.Y("Statistic:N", title=None),
    color=alt.Color("Verdict:N",
                    scale=alt.Scale(domain=["SUPPORTED (> 5)", "NOT SUPPORTED (<= 5)"],
                                    range=["#2c7c3f", "#b0b0b0"]),
                    legend=alt.Legend(title="Hypothesis verdict")),
    tooltip=[alt.Tooltip("Value:Q", format=",.2f"),
             alt.Tooltip("CI low:Q", format=",.2f"),
             alt.Tooltip("CI high:Q", format=",.2f"),
             alt.Tooltip("Threshold:Q")]
)

ci = alt.Chart(stat_df).mark_rule(strokeWidth=2, color="black").encode(
    x="CI low:Q", x2="CI high:Q", y="Statistic:N"
)

thr = alt.Chart(stat_df).mark_rule(color="firebrick", strokeWidth=2, strokeDash=[6, 4]).encode(
    x="Threshold:Q"
)

thr_text = alt.Chart(stat_df).mark_text(
    align="left", dx=5, dy=-38, color="firebrick", fontSize=11
).encode(x="Threshold:Q", text=alt.value("threshold = 5"))

val_text = alt.Chart(stat_df).mark_text(align="left", dx=8, fontSize=12, fontWeight="bold").encode(
    x="Value:Q", y="Statistic:N",
    text=alt.Text("Value:Q", format=",.1f")
)

panel2 = (bar + ci + thr + thr_text + val_text).properties(
    width=680, height=120,
    title=(f"Index of dispersion = {dispersion:,.1f}  "
           f"[95% bootstrap CI {lo:,.1f}, {hi:,.1f}]  vs. hypothesized threshold 5")
)

chart = alt.vconcat(panel1, panel2).properties(
    title=alt.TitleParams(
        text="Are daily queued-job counts over-dispersed?  H: VARIANCE(daily counts) / AVG(daily counts) > 5",
        subtitle=[f"{n} days observed; mean = {mean_count:,.1f}, variance = {var_count:,.1f}"],
        anchor="start", fontSize=14
    )
).resolve_scale(color="independent")
