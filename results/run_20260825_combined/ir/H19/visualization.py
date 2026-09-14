
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Prepare data -------------------------------------------------------
cols = ["partition", "gpus_requested", "cpu_eff"]
d = df[cols].copy()

d["partition"] = d["partition"].astype(str)
d["gpus_requested"] = pd.to_numeric(d["gpus_requested"], errors="coerce")
d["cpu_eff"] = pd.to_numeric(d["cpu_eff"], errors="coerce")

# WITHIN EACH(partition) WHERE CONTAINS(partition, "gpu")
d = d[d["partition"].str.contains("gpu", case=False, na=False)]
d = d.dropna(subset=["gpus_requested", "cpu_eff"])

# Group definitions from the bindings
d["gpu_group"] = np.where(d["gpus_requested"] > 1, "Multi GPU (>1)",
                   np.where(d["gpus_requested"] == 1, "Single GPU (=1)", None))
d = d[d["gpu_group"].notna()]

# ---- Median per partition x group, with bootstrap CI on the difference ---
rng = np.random.default_rng(0)
N_BOOT = 500

rows = []
for part, g in d.groupby("partition"):
    multi = g.loc[g["gpu_group"] == "Multi GPU (>1)", "cpu_eff"].to_numpy(dtype=float)
    single = g.loc[g["gpu_group"] == "Single GPU (=1)", "cpu_eff"].to_numpy(dtype=float)
    if len(multi) < 20 or len(single) < 20:
        continue
    med_m = float(np.median(multi))
    med_s = float(np.median(single))
    diff = med_m - med_s

    boot = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        bm = rng.choice(multi, size=len(multi), replace=True)
        bs = rng.choice(single, size=len(single), replace=True)
        boot[b] = np.median(bm) - np.median(bs)
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))

    rows.append({
        "partition": part,
        "median_multi": med_m,
        "median_single": med_s,
        "median_diff": diff,
        "ci_low": lo,
        "ci_high": hi,
        "n_multi": int(len(multi)),
        "n_single": int(len(single)),
        "supports_hypothesis": "Supported (diff < 0)" if hi < 0 else (
            "Contradicted (diff > 0)" if lo > 0 else "Inconclusive (CI spans 0)")
    })

res = pd.DataFrame(rows)
res = res.sort_values("median_diff")

# ---- Chart --------------------------------------------------------------
base = alt.Chart(res)

bars = base.mark_bar().encode(
    x=alt.X("median_diff:Q",
            title="Median cpu_eff difference (multi-GPU  -  single-GPU)"),
    y=alt.Y("partition:N", sort=alt.SortField(field="median_diff", order="ascending"),
            title="GPU partition"),
    color=alt.Color("supports_hypothesis:N",
                    title="Hypothesis verdict (95% bootstrap CI)",
                    scale=alt.Scale(
                        domain=["Supported (diff < 0)", "Inconclusive (CI spans 0)",
                                "Contradicted (diff > 0)"],
                        range=["#1b7837", "#999999", "#b2182b"])),
    tooltip=[
        alt.Tooltip("partition:N", title="Partition"),
        alt.Tooltip("median_multi:Q", title="Median cpu_eff (multi-GPU)", format=".3f"),
        alt.Tooltip("median_single:Q", title="Median cpu_eff (single-GPU)", format=".3f"),
        alt.Tooltip("median_diff:Q", title="Difference", format=".3f"),
        alt.Tooltip("ci_low:Q", title="CI low", format=".3f"),
        alt.Tooltip("ci_high:Q", title="CI high", format=".3f"),
        alt.Tooltip("n_multi:Q", title="N multi-GPU jobs"),
        alt.Tooltip("n_single:Q", title="N single-GPU jobs"),
    ],
)

ci = base.mark_rule(strokeWidth=2, color="black").encode(
    x=alt.X("ci_low:Q"),
    x2=alt.X2("ci_high:Q"),
    y=alt.Y("partition:N", sort=alt.SortField(field="median_diff", order="ascending")),
)

zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(
    color="black", strokeDash=[4, 4]
).encode(x=alt.X("z:Q"))

chart = (bars + ci + zero).properties(
    width=520,
    height=max(200, 22 * max(len(res), 1)),
    title="Do multi-GPU jobs have lower median CPU efficiency than single-GPU jobs, within each GPU partition?"
).configure_axis(labelLimit=250)
