
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

# ----------------------------------------------------------------------
# Hypothesis: p_value(dip_test([GPU_UTILIZATION_AVG], [])) < 0.01
#   i.e. the distribution of GPU_UTILIZATION_AVG is significantly
#   NON-unimodal (multimodal) by Hartigan's dip test.
# ----------------------------------------------------------------------

x_all = pd.to_numeric(df["GPU_UTILIZATION_AVG"], errors="coerce").dropna().values

# --- subsample for tractability (dip test is O(n log n) but data is ~10M rows)
rng = np.random.default_rng(0)
N_SAMPLE = 20000
if x_all.size > N_SAMPLE:
    x = rng.choice(x_all, size=N_SAMPLE, replace=False)
else:
    x = x_all.copy()
x = np.sort(x)


# ---------------------- Hartigan's dip statistic ----------------------
def dip_statistic(sample):
    """Hartigan & Hartigan (1985) dip statistic: sup-distance between the
    ECDF and the closest unimodal (greatest convex minorant / least concave
    majorant) distribution function.  Implemented via convex-hull based
    GCM/LCM computed on the ECDF."""
    xs = np.sort(np.asarray(sample, dtype=float))
    n = xs.size
    if n < 4:
        return 0.0
    # ECDF bounds (lower and upper step values)
    lo = np.arange(n, dtype=float) / n
    hi = np.arange(1, n + 1, dtype=float) / n

    def gcm(xv, yv):
        # greatest convex minorant via lower convex hull (slopes increasing)
        idx = [0]
        for i in range(1, len(xv)):
            while len(idx) >= 2:
                i1, i2 = idx[-2], idx[-1]
                if (yv[i2] - yv[i1]) * (xv[i] - xv[i1]) >= (yv[i] - yv[i1]) * (xv[i2] - xv[i1]):
                    idx.pop()
                else:
                    break
            idx.append(i)
        return np.array(idx)

    def interp_hull(idx, xv, yv, xq):
        return np.interp(xq, xv[idx], yv[idx])

    # convex minorant of the lower ECDF, concave majorant of the upper ECDF
    g_idx = gcm(xs, lo)
    gcm_vals = interp_hull(g_idx, xs, lo, xs)
    # LCM = reflect
    l_idx = gcm(-xs[::-1], -hi[::-1])
    lcm_vals = -np.interp(-xs, (-xs[::-1])[l_idx], (-hi[::-1])[l_idx])

    d1 = np.max(np.abs(gcm_vals - hi))
    d2 = np.max(np.abs(lcm_vals - lo))
    return float(max(d1, d2) / 2.0)


dip_obs = dip_statistic(x)

# ------- Monte-Carlo null: dip of Uniform samples (Hartigan's reference) -----
B = 500
n = x.size
null_dips = np.empty(B)
for b in range(B):
    null_dips[b] = dip_statistic(rng.random(n))

p_value = float((np.sum(null_dips >= dip_obs) + 1) / (B + 1))
reject = p_value < 0.01

# ------------------------------ panel A: histogram --------------------------
bins = np.arange(0, 102.5, 2.5)
counts, edges = np.histogram(x_all, bins=bins)
hist_df = pd.DataFrame({
    "bin_start": edges[:-1],
    "bin_end": edges[1:],
    "count": counts,
    "proportion": counts / counts.sum(),
})

hist = (
    alt.Chart(hist_df)
    .mark_bar(color="#4c78a8")
    .encode(
        x=alt.X("bin_start:Q", title="GPU_UTILIZATION_AVG (%)", scale=alt.Scale(domain=[0, 100])),
        x2="bin_end:Q",
        y=alt.Y("proportion:Q", title="Proportion of samples"),
        tooltip=[
            alt.Tooltip("bin_start:Q", title="Bin start"),
            alt.Tooltip("bin_end:Q", title="Bin end"),
            alt.Tooltip("count:Q", title="Count", format=","),
            alt.Tooltip("proportion:Q", title="Proportion", format=".4f"),
        ],
    )
    .properties(
        width=460, height=220,
        title="A. Distribution of GPU_UTILIZATION_AVG (full data) — visual check for multimodality",
    )
)

label_df = pd.DataFrame({
    "x": [50],
    "y": [hist_df["proportion"].max() * 0.95],
    "label": [
        "Hartigan dip = %.5f   |   p = %s   |   %s H0 of unimodality at alpha = 0.01"
        % (dip_obs,
           ("< %.4f" % (1.0 / (B + 1)) if p_value <= 1.0 / (B + 1) else "%.4f" % p_value),
           "REJECT" if reject else "FAIL TO REJECT")
    ],
})
hist_text = (
    alt.Chart(label_df)
    .mark_text(align="center", fontSize=12, fontWeight="bold",
               color="#b3232a" if reject else "#333333")
    .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"), text="label:N")
)

panel_a = hist + hist_text

# ------------------- panel B: null distribution of the dip ------------------
null_df = pd.DataFrame({"dip": null_dips})
null_hist = (
    alt.Chart(null_df)
    .mark_bar(color="#bab0ac")
    .encode(
        x=alt.X("dip:Q", bin=alt.Bin(maxbins=40),
                title="Dip statistic (Monte-Carlo null: %d uniform samples, n=%d)" % (B, n)),
        y=alt.Y("count()", title="Null replicates"),
        tooltip=[alt.Tooltip("count()", title="Replicates")],
    )
    .properties(width=460, height=180,
                title="B. Observed dip vs. null distribution (p-value evidence)")
)

obs_df = pd.DataFrame({"dip": [dip_obs],
                       "label": ["observed dip = %.5f" % dip_obs]})
obs_rule = (
    alt.Chart(obs_df)
    .mark_rule(color="#b3232a", size=3)
    .encode(x="dip:Q", tooltip=[alt.Tooltip("dip:Q", title="Observed dip", format=".5f")])
)
obs_lab = (
    alt.Chart(obs_df)
    .mark_text(align="right", dx=-6, dy=-70, color="#b3232a", fontSize=11)
    .encode(x="dip:Q", text="label:N")
)

panel_b = null_hist + obs_rule + obs_lab

chart = (
    alt.vconcat(panel_a, panel_b)
    .properties(
        title=alt.TitleParams(
            text="Hypothesis: p_value(dip_test([GPU_UTILIZATION_AVG])) < 0.01",
            subtitle="Hartigan's dip test for unimodality — small p means the distribution is NOT unimodal",
            anchor="start", fontSize=14,
        )
    )
    .resolve_scale(x="independent", y="independent")
)
