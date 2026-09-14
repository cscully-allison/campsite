import numpy as np
import pandas as pd
import altair as alt
from statsmodels.stats.descriptivestats import sign_test

# ---- Subset: WHERE HOST = "x3001c0s1b0n0" ----
HOST_ID = "x3001c0s1b0n0"
sub = df[df["HOST"] == HOST_ID].copy()

# order by time so the paired (lag-1) structure is meaningful
sub["TIMESTAMP_dt"] = pd.to_datetime(sub["TIMESTAMP"], errors="coerce")
sub = sub.sort_values("TIMESTAMP_dt")

vals = pd.to_numeric(sub["GPU_TEMPERATURE_AVG"], errors="coerce").dropna().to_numpy(dtype=float)

# ---- Paired samples: consecutive observations (the unspecified 'th' pairing) ----
before = vals[:-1]
after = vals[1:]
diffs = after - before

# ---- Wilcoxon signed-rank test (normal approximation on signed ranks) ----
nz = diffs[diffs != 0]
n = nz.size
if n > 0:
    ranks = pd.Series(np.abs(nz)).rank().to_numpy()
    signs = np.sign(nz)
    w_plus = float(ranks[signs > 0].sum())
    w_minus = float(ranks[signs < 0].sum())
    W = min(w_plus, w_minus)
    mu = n * (n + 1.0) / 4.0
    # tie correction on absolute-difference ranks
    _, tie_counts = np.unique(np.abs(nz), return_counts=True)
    tie_term = float(((tie_counts ** 3) - tie_counts).sum())
    sigma = np.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_term / 48.0)
    z = (w_plus - mu) / sigma if sigma > 0 else 0.0
    # two-sided p-value via normal approximation
else:
    W, z, n = np.nan, 0.0, 0

# normal survival function without external libs (erfc via math)
import math
def _two_sided_p(zval):
    return float(math.erfc(abs(zval) / math.sqrt(2.0)))

p_value = _two_sided_p(z) if n > 0 else 1.0

# secondary, non-parametric cross-check using statsmodels sign test
try:
    sign_stat, sign_p = sign_test(diffs, mu0=0)
except Exception:
    sign_stat, sign_p = np.nan, np.nan

median_diff = float(np.median(diffs)) if diffs.size else np.nan
alpha = 0.01
significant = bool(p_value < alpha)

# ---- Build histogram data of paired differences ----
lo, hi = np.percentile(diffs, [0.5, 99.5]) if diffs.size else (-1, 1)
if lo == hi:
    lo, hi = lo - 1, hi + 1
clipped = np.clip(diffs, lo, hi)
counts, edges = np.histogram(clipped, bins=60)
hist = pd.DataFrame({
    "diff_start": edges[:-1],
    "diff_end": edges[1:],
    "count": counts,
})
hist["sign_group"] = np.where(hist["diff_start"] + (hist["diff_end"] - hist["diff_start"]) / 2 >= 0,
                              "increase", "decrease")

ref = pd.DataFrame({"zero": [0.0]})
med = pd.DataFrame({"median_diff": [median_diff]})

label = (
    f"Wilcoxon signed-rank (paired consecutive samples), HOST={HOST_ID}\n"
    f"n pairs = {diffs.size:,}   nonzero = {n:,}\n"
    f"W = {W:,.0f}   z = {z:.3f}   p = {p_value:.3g}\n"
    f"sign-test p = {sign_p:.3g}\n"
    f"median paired diff = {median_diff:.4f} degC\n"
    f"HYPOTHESIS p < 0.01  ->  {'SUPPORTED' if significant else 'NOT SUPPORTED'}"
)
ann = pd.DataFrame({"x": [lo], "y": [counts.max() if counts.size else 1], "label": [label]})

bars = alt.Chart(hist).mark_bar().encode(
    x=alt.X("diff_start:Q", title="Paired difference in GPU_TEMPERATURE_AVG (later - earlier), degC"),
    x2="diff_end:Q",
    y=alt.Y("count:Q", title="Number of paired samples"),
    color=alt.Color("sign_group:N", title="Direction",
                    scale=alt.Scale(domain=["decrease", "increase"],
                                    range=["#4c78a8", "#e45756"])),
    tooltip=["diff_start:Q", "diff_end:Q", "count:Q", "sign_group:N"],
)

zero_rule = alt.Chart(ref).mark_rule(color="black", strokeWidth=2).encode(x="zero:Q")

median_rule = alt.Chart(med).mark_rule(color="green", strokeDash=[6, 4], strokeWidth=2).encode(
    x="median_diff:Q", tooltip=["median_diff:Q"]
)

text = alt.Chart(ann).mark_text(align="left", baseline="top", dx=5, dy=-40,
                                fontSize=11, lineBreak="\n").encode(
    x="x:Q", y="y:Q", text="label:N"
)

chart = (bars + zero_rule + median_rule + text).properties(
    width=650, height=380,
    title=f"Paired differences of GPU_TEMPERATURE_AVG on {HOST_ID}: is the signed-rank p < 0.01?"
)
