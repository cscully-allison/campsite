
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ---- Prepare data -------------------------------------------------------
d = df[["NODES_REQUESTED", "RUNTIME_SECONDS"]].dropna().copy()
d = d[(d["NODES_REQUESTED"] > 0) & (d["RUNTIME_SECONDS"] > 0)]

# Efficiency-style metric: runtime seconds per requested node
d["RUNTIME_PER_NODE"] = d["RUNTIME_SECONDS"] / d["NODES_REQUESTED"]

d = d[(d["NODES_REQUESTED"] == 1) | (d["NODES_REQUESTED"] >= 16)]
d["Group"] = np.where(d["NODES_REQUESTED"] == 1, "1_node", "16_nodes")

# ---- Bootstrap CIs for the median of each group --------------------------
rng = np.random.default_rng(0)
n_boot = 2000
rows = []
boot_diff = {}
for g, sub in d.groupby("Group"):
    vals = sub["RUNTIME_PER_NODE"].to_numpy()
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, min(n, 20000)))
    boots = np.median(vals[idx], axis=1)
    boot_diff[g] = boots
    rows.append({
        "Group": g,
        "median_runtime_per_node": float(np.median(vals)),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_jobs": int(n),
    })

summary = pd.DataFrame(rows)

# Bootstrap distribution of the difference (>=16 minus 1 node)
diff = boot_diff["16_nodes"] - boot_diff["1_node"]
p_lower = float(np.mean(diff >= 0))  # prob. that >=16 group is NOT lower
obs_diff = (summary.loc[summary.Group == "16_nodes", "median_runtime_per_node"].iloc[0]
            - summary.loc[summary.Group == "1_node", "median_runtime_per_node"].iloc[0])

summary["label"] = summary.apply(
    lambda r: f"median={r['median_runtime_per_node']:.1f}s  (n={r['n_jobs']:,})", axis=1)

subtitle = (f"Difference in medians (>=16 minus 1 node) = {obs_diff:.1f} s/node; "
            f"bootstrap 95% CI [{np.percentile(diff,2.5):.1f}, {np.percentile(diff,97.5):.1f}]; "
            f"P(diff >= 0) = {p_lower:.3f}")

# ---- Chart --------------------------------------------------------------
base = alt.Chart(summary)

bars = base.mark_bar(size=60).encode(
    x=alt.X("Group:N", title="Requested node count group",
            sort=["1_node", "16_nodes"]),
    y=alt.Y("median_runtime_per_node:Q",
            title="Median RUNTIME_SECONDS / NODES_REQUESTED (s per node)"),
    color=alt.Color("Group:N", legend=None),
    tooltip=["Group:N", "median_runtime_per_node:Q", "ci_low:Q", "ci_high:Q", "n_jobs:Q"],
)

ci = base.mark_rule(size=3, color="black").encode(
    x=alt.X("Group:N", sort=["1_node", "16_nodes"]),
    y="ci_low:Q",
    y2="ci_high:Q",
)

labels = base.mark_text(dy=-12, color="black").encode(
    x=alt.X("Group:N", sort=["1_node", "16_nodes"]),
    y="ci_high:Q",
    text="label:N",
)

chart = (bars + ci + labels).properties(
    width=320, height=340,
    title=alt.TitleParams(
        text="Median runtime per requested node: 1-node vs >=16-node jobs",
        subtitle=subtitle,
    ),
)
