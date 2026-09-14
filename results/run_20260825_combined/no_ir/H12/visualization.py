
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

alt.data_transformers.disable_max_rows()

# ---- Defensive preparation: make sure HOST is a real column ----
d = df.copy()
if "HOST" not in d.columns:
    d = d.reset_index()
d = d[["HOST", "GPU_TEMPERATURE_AVG"]].dropna()
d["HOST"] = d["HOST"].astype(str)
d["hot"] = (d["GPU_TEMPERATURE_AVG"] >= 54.25).astype(int)

# ---- Subsample for tractability (stratified by host, capped per host) ----
rng = np.random.default_rng(0)
MAX_PER_HOST = 400
sampled = []
for host, grp in d.groupby("HOST"):
    sampled.append(grp.sample(n=min(len(grp), MAX_PER_HOST), random_state=0))
model_df = pd.concat(sampled, ignore_index=True)[["HOST", "hot"]]

# ---- Mixed-effects logistic model: hot ~ 1 + (1 | HOST) ----
vc_formulas = {"HOST": "0 + C(HOST)"}
mod = BinomialBayesMixedGLM.from_formula("hot ~ 1", vc_formulas, model_df)
res = mod.fit_vb()

# Fixed intercept posterior (fleet average, random effect = 0)
fe_mean = float(res.fe_mean[0])
fe_sd = float(res.fe_sd[0])

# Random intercept posteriors, one per host
host_levels = [str(n).split("[")[-1].rstrip("]").replace("C(HOST)", "").strip()
               for n in res.model.vc_names]
# Fallback: recover host labels in the order used by the design matrix
if len(host_levels) != len(res.vcp_mean) + len(res.vc_mean):
    pass
vc_mean = np.asarray(res.vc_mean, dtype=float)
vc_sd = np.asarray(res.vc_sd, dtype=float)
labels = [str(n) for n in res.model.vc_names][: len(vc_mean)]
clean_labels = []
for lab in labels:
    s = lab
    if "[" in s:
        s = s[s.rfind("[") + 1: s.rfind("]")] if "]" in s else s[s.rfind("[") + 1:]
    s = s.replace("T.", "").replace("C(HOST)", "").strip()
    clean_labels.append(s)

# ---- Posterior draws -> median hot probability per host ----
NDRAW = 4000
fe_draws = rng.normal(fe_mean, fe_sd, size=(NDRAW, 1))
re_draws = rng.normal(vc_mean[None, :], vc_sd[None, :], size=(NDRAW, len(vc_mean)))
p_host = 1.0 / (1.0 + np.exp(-(fe_draws + re_draws)))
p_med = np.median(p_host, axis=0)

p_fleet_draws = 1.0 / (1.0 + np.exp(-fe_draws[:, 0]))
p_fleet = float(np.median(p_fleet_draws))

post = pd.DataFrame({"HOST": clean_labels, "p_median": p_med})
post = post.sort_values("p_median", ascending=False).reset_index(drop=True)
post["rank"] = np.arange(1, len(post) + 1)

# Posterior of the gap (max host - fleet average), per draw
gap_draws = p_host.max(axis=1) - p_fleet_draws
gap_median = float(np.median(gap_draws))
gap_lo, gap_hi = [float(v) for v in np.percentile(gap_draws, [2.5, 97.5])]
top_host = post.loc[0, "HOST"]
top_p = float(post.loc[0, "p_median"])
supported = "SUPPORTED" if gap_median >= 0.10 else "NOT SUPPORTED"

base = alt.Chart(post)

points = base.mark_point(filled=True, size=18, opacity=0.6, color="#4c78a8").encode(
    x=alt.X("rank:Q", title="Hosts ranked by posterior median hot-reading probability"),
    y=alt.Y("p_median:Q", title="Posterior median P(hot reading)",
            scale=alt.Scale(domain=[0, max(0.6, top_p * 1.15)])),
    tooltip=[alt.Tooltip("HOST:N"), alt.Tooltip("p_median:Q", format=".3f"),
             alt.Tooltip("rank:Q")],
)

ref = pd.DataFrame({
    "y": [p_fleet, p_fleet + 0.10],
    "label": [f"Fleet average = {p_fleet:.3f}",
              f"Fleet average + 0.10 = {p_fleet + 0.10:.3f}"],
})
rules = alt.Chart(ref).mark_rule(strokeDash=[6, 4], color="#e45756").encode(
    y="y:Q", tooltip=["label:N"]
)
rule_text = alt.Chart(ref).mark_text(align="left", dx=5, dy=-6, fontSize=11,
                                     color="#e45756").encode(
    x=alt.value(5), y="y:Q", text="label:N"
)

top_pt = alt.Chart(post.head(1)).mark_point(
    filled=True, size=140, color="#f58518", shape="triangle-up"
).encode(x="rank:Q", y="p_median:Q",
         tooltip=[alt.Tooltip("HOST:N"), alt.Tooltip("p_median:Q", format=".3f")])

gap_band = alt.Chart(pd.DataFrame({
    "x": [1], "x2": [len(post)], "y": [p_fleet], "y2": [top_p]
})).mark_rect(opacity=0.10, color="#f58518").encode(
    x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q"
)

ann = alt.Chart(pd.DataFrame({
    "x": [len(post) * 0.35],
    "y": [max(0.6, top_p * 1.15) * 0.93],
    "t": [f"Top host {top_host}: {top_p:.3f} vs fleet {p_fleet:.3f} | "
          f"gap median = {gap_median:.3f} (95% CrI {gap_lo:.3f}–{gap_hi:.3f}) -> {supported} (>=0.10)"],
})).mark_text(align="left", fontSize=12, fontWeight="bold", color="black").encode(
    x="x:Q", y="y:Q", text="t:N"
)

chart = (gap_band + points + top_pt + rules + rule_text + ann).properties(
    width=680, height=380,
    title="Mixed-effects logistic model (random intercept by HOST): per-host posterior median P(GPU_TEMPERATURE_AVG >= 54.25)"
)
