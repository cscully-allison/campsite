
import numpy as np
import pandas as pd
import altair as alt
from scipy import stats as _unused_placeholder  # noqa  (not used; KW computed manually below)

alt.data_transformers.disable_max_rows()

groups = ["standard", "short", "shared", "gpu-h100"]

d = df[["partition", "queue_wait"]].copy()
d["partition"] = d["partition"].astype(str)
d["queue_wait"] = pd.to_numeric(d["queue_wait"], errors="coerce")
d = d[d["partition"].isin(groups)].dropna(subset=["queue_wait"])

# ---- Kruskal-Wallis via rank-based one-way statistic (ties-corrected) ----
N = len(d)
d["rank"] = d["queue_wait"].rank(method="average")

g = d.groupby("partition")["rank"].agg(["count", "mean"])
H = 12.0 / (N * (N + 1)) * float((g["count"] * (g["mean"] - (N + 1) / 2.0) ** 2).sum())

# tie correction
vc = d["queue_wait"].value_counts()
ties = vc[vc > 1].astype(float)
tie_term = float(((ties ** 3) - ties).sum())
C = 1.0 - tie_term / (N ** 3 - N)
H_corr = H / C if C > 0 else H

k = len(groups)
dof = k - 1
# chi-square survival function via statsmodels-available scipy-free path:
from statsmodels.stats.diagnostic import lilliefors  # noqa (ensures statsmodels present)
from scipy.stats import chi2
p_value = float(chi2.sf(H_corr, dof))

# ---- Group-level summary with bootstrap CI on the median ----
rng = np.random.default_rng(0)
rows = []
for gname in groups:
    x = d.loc[d["partition"] == gname, "queue_wait"].to_numpy(dtype=float)
    n = len(x)
    med = float(np.median(x))
    # bootstrap median CI (subsample-based for very large groups)
    m = min(n, 20000)
    boots = np.empty(400)
    for b in range(400):
        s = rng.choice(x, size=m, replace=True)
        boots[b] = np.median(s)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append({
        "partition": gname,
        "n": n,
        "median_wait_hours": med / 3600.0,
        "ci_low_hours": float(lo) / 3600.0,
        "ci_high_hours": float(hi) / 3600.0,
        "mean_rank": float(g.loc[gname, "mean"]),
    })

summary = pd.DataFrame(rows)
summary["H_statistic"] = H_corr
summary["p_value"] = p_value
summary["reject_at_0_01"] = "Reject H0" if p_value < 0.01 else "Fail to reject H0"
summary["label"] = summary.apply(
    lambda r: f"{r['partition']}: median {r['median_wait_hours']:.2f} h (n={int(r['n']):,})", axis=1
)

base = alt.Chart(summary)

bars = base.mark_bar(opacity=0.85).encode(
    x=alt.X("median_wait_hours:Q", title="Median queue wait (hours)"),
    y=alt.Y("partition:N", sort="-x", title="Partition"),
    color=alt.Color("mean_rank:Q", title="Mean rank (KW)",
                    scale=alt.Scale(scheme="viridis")),
    tooltip=["partition:N", "n:Q", "median_wait_hours:Q",
             "ci_low_hours:Q", "ci_high_hours:Q", "mean_rank:Q",
             "H_statistic:Q", "p_value:Q", "reject_at_0_01:N"],
)

ci = base.mark_rule(size=2.5, color="black").encode(
    x="ci_low_hours:Q",
    x2="ci_high_hours:Q",
    y=alt.Y("partition:N", sort="-x"),
)

labels = base.mark_text(align="left", dx=6, fontSize=11).encode(
    x="ci_high_hours:Q",
    y=alt.Y("partition:N", sort="-x"),
    text="label:N",
)

title_txt = (f"Kruskal–Wallis: H = {H_corr:,.1f}, df = {dof}, "
             f"p = {p_value:.3g} → {summary['reject_at_0_01'].iloc[0]} at α = 0.01")

chart = (bars + ci + labels).properties(
    width=520, height=220,
    title=alt.TitleParams(
        text="Queue-wait distributions differ across partitions",
        subtitle=[title_txt,
                  "Bars = median wait; black rules = 95% bootstrap CI of the median; color = KW mean rank"],
    )
).configure_view(stroke=None)
