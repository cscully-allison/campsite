
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

THRESH_EFF = 0.030006
THRESH_SHARE = 0.25

# --- Scope: WITHIN EACH(state_simple) WHERE state_simple = "COMPLETED" ---
d = df[["state_simple", "cpu_eff", "cpu_energy_tdp_estimated_max_watt_hours"]].copy()
d["state_simple"] = d["state_simple"].astype(str)
d = d[d["state_simple"] == "COMPLETED"]

d["cpu_eff"] = pd.to_numeric(d["cpu_eff"], errors="coerce").astype("float64")
d["energy"] = pd.to_numeric(
    d["cpu_energy_tdp_estimated_max_watt_hours"], errors="coerce"
).astype("float64")
d = d.dropna(subset=["cpu_eff", "energy"])

d["group"] = np.where(d["cpu_eff"] <= THRESH_EFF, "Low cpu_eff (<= 0.030006)", "Rest (cpu_eff > 0.030006)")

total_energy = d["energy"].sum()
low_energy = d.loc[d["group"] == "Low cpu_eff (<= 0.030006)", "energy"].sum()
share_low = low_energy / total_energy if total_energy > 0 else np.nan

# --- Bootstrap CI for the energy share (job-level resampling) ---
rng = np.random.default_rng(0)
energy_vals = d["energy"].to_numpy()
is_low = (d["group"] == "Low cpu_eff (<= 0.030006)").to_numpy()
low_vals = energy_vals * is_low

n = len(energy_vals)
n_boot = 400
sample_n = min(n, 200000)  # subsample for tractability on very large data
boot = np.empty(n_boot)
for b in range(n_boot):
    idx = rng.integers(0, n, sample_n)
    tot = energy_vals[idx].sum()
    boot[b] = low_vals[idx].sum() / tot if tot > 0 else np.nan
ci_lo, ci_hi = np.nanpercentile(boot, [2.5, 97.5])

# --- Assemble stacked-share data ---
summary = (
    d.groupby("group", as_index=False)["energy"].sum().rename(columns={"energy": "energy_wh"})
)
summary["share"] = summary["energy_wh"] / total_energy
summary["state"] = "COMPLETED"
summary["share_pct_label"] = (summary["share"] * 100).round(1).astype(str) + "%"

order_map = {"Low cpu_eff (<= 0.030006)": 0, "Rest (cpu_eff > 0.030006)": 1}
summary["stack_order"] = summary["group"].map(order_map)

bars = (
    alt.Chart(summary)
    .mark_bar()
    .encode(
        x=alt.X("share:Q", stack="zero", title="Share of total estimated max CPU energy (COMPLETED jobs)",
                axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("state:N", title=None),
        color=alt.Color("group:N", title="Job group",
                        scale=alt.Scale(domain=list(order_map.keys()),
                                        range=["#d62728", "#c7c7c7"])),
        order=alt.Order("stack_order:Q"),
        tooltip=[
            alt.Tooltip("group:N", title="Group"),
            alt.Tooltip("energy_wh:Q", title="Energy (Wh)", format=",.0f"),
            alt.Tooltip("share:Q", title="Share", format=".3%"),
        ],
    )
)

labels = (
    alt.Chart(summary)
    .mark_text(color="black", fontWeight="bold")
    .encode(
        x=alt.X("share:Q", stack="zero", bandPosition=0.5),
        y=alt.Y("state:N"),
        text=alt.Text("share_pct_label:N"),
        order=alt.Order("stack_order:Q"),
        detail="group:N",
    )
)

thresh_df = pd.DataFrame({"t": [THRESH_SHARE], "lbl": ["hypothesized threshold = 25%"]})
rule = (
    alt.Chart(thresh_df)
    .mark_rule(color="black", strokeDash=[6, 4], size=2)
    .encode(x=alt.X("t:Q"), tooltip=alt.Tooltip("lbl:N", title="Threshold"))
)
rule_text = (
    alt.Chart(thresh_df)
    .mark_text(color="black", dy=-45, align="left", dx=4)
    .encode(x=alt.X("t:Q"), text=alt.Text("lbl:N"))
)

ci_df = pd.DataFrame({
    "state": ["COMPLETED"],
    "lo": [ci_lo],
    "hi": [ci_hi],
    "share": [share_low],
})
ci_rule = (
    alt.Chart(ci_df)
    .mark_rule(color="black", size=3)
    .encode(
        x=alt.X("lo:Q"),
        x2=alt.X2("hi:Q"),
        y=alt.Y("state:N"),
        tooltip=[
            alt.Tooltip("share:Q", title="Low-eff energy share", format=".3%"),
            alt.Tooltip("lo:Q", title="Bootstrap CI low", format=".3%"),
            alt.Tooltip("hi:Q", title="Bootstrap CI high", format=".3%"),
        ],
    )
)
ci_pt = (
    alt.Chart(ci_df)
    .mark_point(color="black", filled=True, size=80)
    .encode(x=alt.X("share:Q"), y=alt.Y("state:N"))
)

verdict = (
    "SUPPORTED" if share_low > THRESH_SHARE else "NOT SUPPORTED"
)
note_df = pd.DataFrame({
    "txt": [
        f"Low-cpu_eff share = {share_low:.1%}  (95% bootstrap CI {ci_lo:.1%}–{ci_hi:.1%})  vs 25% threshold -> {verdict}"
    ]
})
note = (
    alt.Chart(note_df)
    .mark_text(align="left", fontWeight="bold", dy=0)
    .encode(x=alt.value(5), y=alt.value(10), text="txt:N")
)

chart = (
    alt.layer(bars, labels, rule, rule_text, ci_rule, ci_pt, note)
    .properties(
        width=640,
        height=140,
        title="Do low-CPU-efficiency COMPLETED jobs account for >25% of estimated max CPU energy?",
    )
    .resolve_scale(color="independent")
)
