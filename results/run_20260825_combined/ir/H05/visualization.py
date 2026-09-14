
import numpy as np
import pandas as pd
import altair as alt
from itertools import combinations

alt.data_transformers.disable_max_rows()

PARTS = ["standard", "short", "shared", "gpu-h100"]

d = df[["partition", "queue_wait"]].copy()
d["partition"] = d["partition"].astype(str)
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d = d[d["partition"].isin(PARTS)].dropna(subset=["queue_wait"])

rng = np.random.default_rng(0)
MAXN = 30000   # subsample cap per partition for bootstrap tractability
B = 500        # bootstrap replicates

samples = {}
medians = {}
counts = {}
for p in PARTS:
    v = d.loc[d["partition"] == p, "queue_wait"].to_numpy(dtype=float)
    counts[p] = int(v.size)
    medians[p] = float(np.median(v)) if v.size else np.nan
    if v.size > MAXN:
        v = rng.choice(v, size=MAXN, replace=False)
    samples[p] = v

# bootstrap median distribution per partition
boot_med = {}
for p in PARTS:
    v = samples[p]
    if v.size == 0:
        boot_med[p] = np.full(B, np.nan)
        continue
    idx = rng.integers(0, v.size, size=(B, v.size))
    boot_med[p] = np.median(v[idx], axis=1)

rows = []
for a, b in combinations(PARTS, 2):
    diff = medians[a] - medians[b]
    bd = boot_med[a] - boot_med[b]
    lo, hi = np.percentile(bd, [2.5, 97.5])
    rows.append({
        "pair": f"{a} - {b}",
        "partition a": a,
        "partition b": b,
        "median diff hours": diff / 3600.0,
        "ci low hours": lo / 3600.0,
        "ci high hours": hi / 3600.0,
        "median a hours": medians[a] / 3600.0,
        "median b hours": medians[b] / 3600.0,
        "n a": counts[a],
        "n b": counts[b],
        "differs from zero": "differs (CI excludes 0)" if (lo > 0 or hi < 0) else "no difference (CI includes 0)",
    })

res = pd.DataFrame(rows)
res["label"] = res["median diff hours"].map(lambda x: f"{x:+.2f} h")

order = res.reindex(res["median diff hours"].abs().sort_values(ascending=False).index)["pair"].tolist()

base = alt.Chart(res)

ci = base.mark_rule(size=3).encode(
    y=alt.Y("pair:N", sort=order, title="Partition pair ($a - $b)"),
    x=alt.X("ci low hours:Q", title="Difference in median queue wait (hours)"),
    x2="ci high hours:Q",
    color=alt.Color("differs from zero:N",
                    scale=alt.Scale(domain=["differs (CI excludes 0)", "no difference (CI includes 0)"],
                                    range=["#1f77b4", "#d62728"]),
                    title="Bootstrap 95% CI"),
    tooltip=["pair", "median a hours", "median b hours", "median diff hours",
             "ci low hours", "ci high hours", "n a", "n b", "differs from zero"],
)

pts = base.mark_point(filled=True, size=110).encode(
    y=alt.Y("pair:N", sort=order),
    x=alt.X("median diff hours:Q"),
    color=alt.Color("differs from zero:N",
                    scale=alt.Scale(domain=["differs (CI excludes 0)", "no difference (CI includes 0)"],
                                    range=["#1f77b4", "#d62728"]),
                    title="Bootstrap 95% CI"),
    tooltip=["pair", "median diff hours", "ci low hours", "ci high hours"],
)

labels = base.mark_text(align="left", dx=8, fontSize=11).encode(
    y=alt.Y("pair:N", sort=order),
    x=alt.X("ci high hours:Q"),
    text="label:N",
)

zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(
    strokeDash=[5, 5], color="black"
).encode(x="z:Q")

chart = (ci + pts + labels + zero).properties(
    width=620, height=240,
    title="Pairwise difference in MEDIAN(queue_wait) across partitions (bootstrap 95% CI); hypothesis: every pair differs from 0"
)
