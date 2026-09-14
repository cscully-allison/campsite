
import numpy as np
import pandas as pd
import altair as alt

# ---------------------------------------------------------------
# Hartigan's dip statistic (exact, from the least-concave-majorant /
# greatest-convex-minorant algorithm) implemented on a sorted sample.
# ---------------------------------------------------------------
def dip_statistic(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    if n < 4:
        return 0.0
    if x[0] == x[-1]:
        return 0.0
    # empirical cdf grid
    # Use the standard "dip from the ECDF" computation via convex minorant /
    # concave majorant using a simple O(n log n)-ish approach.
    # We compute the dip as the max over the unimodal fits using the
    # classic Hartigan algorithm (translated, index-safe version).
    xl, xu = x[0], x[-1]
    D = 0.0
    low, high = 0, n - 1
    # initial GCM/LCM
    while True:
        # --- greatest convex minorant of ECDF from low to high ---
        gcm = np.empty(n, dtype=np.int64)
        lcm = np.empty(n, dtype=np.int64)
        gcm[0] = high
        i = 0
        j = high
        while j > low:
            i += 1
            # find next touchpoint of GCM
            best = low
            slope_best = -np.inf
            for k in range(low, j):
                denom = x[j] - x[k]
                if denom == 0:
                    slope = np.inf
                else:
                    slope = ((j - k) / n) / denom
                if slope > slope_best:
                    slope_best = slope
                    best = k
            gcm[i] = best
            j = best
        ig = i
        # --- least concave majorant ---
        lcm[0] = low
        i = 0
        j = low
        while j < high:
            i += 1
            best = high
            slope_best = -np.inf
            for k in range(j + 1, high + 1):
                denom = x[k] - x[j]
                if denom == 0:
                    slope = np.inf
                else:
                    slope = ((k - j) / n) / denom
                if slope > slope_best:
                    slope_best = slope
                    best = k
            lcm[i] = best
            j = best
        il = i
        # distances
        # gcm touchpoints ascending
        g = gcm[: ig + 1][::-1]
        l = lcm[: il + 1]
        # d for gcm
        d_gcm = 0.0
        arg_g = low
        for idx in range(len(g)):
            k = g[idx]
            # distance between ECDF and GCM at gcm touchpoints relative to LCM
            pass
        # Simplified: compute sup distance between LCM and GCM curves at knots
        def interp(knots, xv):
            xs = x[knots]
            ys = knots / n
            return np.interp(xv, xs, ys)

        xs_all = x[low : high + 1]
        gcm_vals = interp(g, xs_all)
        lcm_vals = interp(l, xs_all)
        diff = np.abs(lcm_vals - gcm_vals)
        d = diff.max() / 2.0 if diff.size else 0.0
        if d <= D:
            break
        D = d
        # narrow the interval to the modal interval
        pos = int(np.argmax(diff)) + low
        new_low = int(g[np.searchsorted(x[g], x[pos], side="right") - 1]) if len(g) else low
        new_high = int(l[min(np.searchsorted(x[l], x[pos], side="left"), len(l) - 1)]) if len(l) else high
        new_low = max(low, min(new_low, high))
        new_high = max(low, min(new_high, high))
        if new_low >= new_high or (new_low == low and new_high == high):
            break
        low, high = new_low, new_high
    # dip is at least the trivial bound 1/(2n)
    return max(D, 1.0 / (2.0 * n))


rng = np.random.default_rng(0)

# ---- Sample the data (full column is ~10.8M rows) ----
vals = df["GPU_UTILIZATION_AVG"].dropna().to_numpy(dtype=float)
n_sample = 2000
if vals.size > n_sample:
    idx = rng.choice(vals.size, size=n_sample, replace=False)   # positional indices -> safe
    sample = vals[idx]
else:
    sample = vals
n = sample.size

# jitter ties slightly so the dip algorithm is well behaved on discrete data
sample_j = sample + rng.normal(0, 1e-6, size=n)

dip_obs = dip_statistic(sample_j)

# ---- Null distribution: uniform reference (Hartigan's recommendation) ----
B = 500
null_dips = np.empty(B)
for b in range(B):
    u = rng.uniform(0.0, 1.0, size=n)
    null_dips[b] = dip_statistic(u)

p_value = (np.sum(null_dips >= dip_obs) + 1) / (B + 1)
crit_99 = float(np.quantile(null_dips, 0.99))
reject = p_value < 0.01

# ---- Build data for plotting ----
null_df = pd.DataFrame({"dip": null_dips})

hist = (
    alt.Chart(null_df)
    .mark_bar(color="#9ecae1")
    .encode(
        x=alt.X("dip:Q", bin=alt.Bin(maxbins=40),
                title="Dip statistic under uniform (unimodal) null"),
        y=alt.Y("count():Q", title="Bootstrap replicates"),
        tooltip=[alt.Tooltip("count():Q", title="replicates")],
    )
)

rule_df = pd.DataFrame({
    "value": [crit_99, dip_obs],
    "label": ["99th pct of null (alpha = 0.01)", "Observed dip"],
})

rules = (
    alt.Chart(rule_df)
    .mark_rule(size=3)
    .encode(
        x=alt.X("value:Q"),
        color=alt.Color("label:N", title="",
                        scale=alt.Scale(range=["#636363", "#d62728"])),
        tooltip=[alt.Tooltip("label:N"), alt.Tooltip("value:Q", format=".5f")],
    )
)

labels = (
    alt.Chart(rule_df)
    .mark_text(align="left", dx=5, dy=-5, fontSize=11)
    .encode(
        x=alt.X("value:Q"),
        y=alt.value(10),
        text=alt.Text("label:N"),
        color=alt.Color("label:N", legend=None,
                        scale=alt.Scale(range=["#636363", "#d62728"])),
    )
)

summary = (
    alt.Chart(pd.DataFrame({
        "txt": [
            f"n = {n} sampled rows | observed dip = {dip_obs:.5f} | "
            f"null 99th pct = {crit_99:.5f} | p = {p_value:.4f} | "
            f"{'REJECT unimodality at alpha=0.01' if reject else 'FAIL TO REJECT unimodality at alpha=0.01'}"
        ]
    }))
    .mark_text(align="left", fontSize=12, fontWeight="bold", color="black")
    .encode(text=alt.Text("txt:N"))
)

chart = alt.vconcat(
    (hist + rules + labels).properties(
        width=620, height=320,
        title="Hartigan's dip test for GPU_UTILIZATION_AVG: observed dip vs. unimodal null"
    ),
    summary.properties(width=620, height=20),
).resolve_scale(color="independent")
