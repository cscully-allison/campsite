
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.stats.proportion as smp

# --- Filter to completed jobs with valid cpu_eff and energy ---
d = df[(df["state_simple"] == "COMPLETED")].copy()
d["cpu_eff"] = pd.to_numeric(d["cpu_eff"], errors="coerce")
d["energy"] = pd.to_numeric(d["cpu_energy_tdp_estimated_max_watt_hours"], errors="coerce")
d = d.dropna(subset=["cpu_eff", "energy"])
d = d[d["energy"] >= 0]

THRESH = 0.030006
d["group"] = np.where(d["cpu_eff"] <= THRESH, "cpu_eff <= 0.030006", "cpu_eff > 0.030006")

total_energy = d["energy"].sum()
grp = d.groupby("group", as_index=False).agg(energy_sum=("energy", "sum"), n_jobs=("energy", "size"))
grp["share"] = grp["energy_sum"] / total_energy

low_energy = float(grp.loc[grp["group"] == "cpu_eff <= 0.030006", "energy_sum"].iloc[0])
low_share = low_energy / total_energy

# --- Bootstrap CI for the energy share of the low-efficiency group ---
rng = np.random.default_rng(0)
e = d["energy"].to_numpy(dtype=float)
is_low = (d["cpu_eff"].to_numpy(dtype=float) <= THRESH)
n = len(e)
B = 500
boot = np.empty(B)
for b in range(B):
    idx = rng.integers(0, n, n)
    es = e[idx]
    tot = es.sum()
    boot[b] = es[is_low[idx]].sum() / tot if tot > 0 else np.nan
lo, hi = np.nanpercentile(boot, [2.5, 97.5])

plot_df = grp.copy()
plot_df["ci_low"] = np.where(plot_df["group"] == "cpu_eff <= 0.030006", lo, np.nan)
plot_df["ci_high"] = np.where(plot_df["group"] == "cpu_eff <= 0.030006", hi, np.nan)
plot_df["label"] = (plot_df["share"] * 100).round(1).astype(str) + "%  (n=" + plot_df["n_jobs"].astype(str) + ")"
plot_df["verdict"] = np.where(
    plot_df["group"] == "cpu_eff <= 0.030006",
    "Supported (CI above 25%)" if lo > 0.25 else ("Rejected (CI below 25%)" if hi < 0.25 else "Inconclusive"),
    "reference group",
)

base = alt.Chart(plot_df)

bars = base.mark_bar().encode(
    x=alt.X("group:N", title="CPU efficiency group (COMPLETED jobs)", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("share:Q", title="Share of total cpu_energy_tdp_estimated_max_watt_hours",
            axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("group:N", legend=None),
    tooltip=["group:N", alt.Tooltip("share:Q", format=".3f"), "n_jobs:Q",
             alt.Tooltip("energy_sum:Q", format=".3s"),
             alt.Tooltip("ci_low:Q", format=".3f"), alt.Tooltip("ci_high:Q", format=".3f"),
             "verdict:N"],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    x=alt.X("group:N"), y="ci_low:Q", y2="ci_high:Q"
)

labels = base.mark_text(dy=-12, fontSize=12).encode(
    x=alt.X("group:N"), y="share:Q", text="label:N"
)

thresh_rule = alt.Chart(pd.DataFrame({"y": [0.25]})).mark_rule(
    color="red", strokeDash=[6, 4], strokeWidth=2
).encode(y="y:Q")

thresh_text = alt.Chart(pd.DataFrame({"y": [0.25], "t": ["25% threshold"]})).mark_text(
    align="left", dx=-140, dy=-8, color="red"
).encode(y="y:Q", text="t:N")

chart = (bars + ci + labels + thresh_rule + thresh_text).properties(
    width=380, height=340,
    title=alt.TitleParams(
        text="Do low-CPU-efficiency completed jobs consume >25% of estimated max CPU energy?",
        subtitle=[
            f"Low-eff share = {low_share:.1%} (95% bootstrap CI: {lo:.1%}–{hi:.1%}); "
            f"{'SUPPORTED' if lo > 0.25 else ('REJECTED' if hi < 0.25 else 'INCONCLUSIVE')}"
        ],
    ),
)
