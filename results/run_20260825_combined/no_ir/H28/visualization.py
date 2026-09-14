
import numpy as np
import pandas as pd
import altair as alt
from statsmodels.base.model import GenericLikelihoodModel
from scipy import stats  # not used; avoid

# ---------- Data ----------
x = df['RUNTIME_SECONDS'].dropna().astype(float)
x = x[x >= 0]
y = np.log1p(x.values)
n = y.size

# Subsample for tractability but keep it large
rng = np.random.default_rng(0)
if n > 200000:
    y = rng.choice(y, size=200000, replace=False)
    n = y.size

# ---------- Helper: normal pdf ----------
def npdf(v, mu, sd):
    sd = max(sd, 1e-8)
    return np.exp(-0.5 * ((v - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

# ---------- Model 1: single normal on log1p (i.e., lognormal-type, 2 params) ----------
mu1 = y.mean()
sd1 = y.std(ddof=0)
ll1 = np.sum(np.log(np.maximum(npdf(y, mu1, sd1), 1e-300)))
k1 = 2
bic1 = k1 * np.log(n) - 2 * ll1

# ---------- Model 2: two-component normal mixture via EM (5 free params) ----------
# init with quantile split
q = np.quantile(y, [0.25, 0.75])
mu = np.array([q[0], q[1]])
sd = np.array([y.std() / 2 + 1e-3, y.std() / 2 + 1e-3])
w = np.array([0.5, 0.5])

ll_old = -np.inf
for it in range(500):
    p0 = w[0] * npdf(y, mu[0], sd[0])
    p1 = w[1] * npdf(y, mu[1], sd[1])
    tot = p0 + p1
    tot = np.maximum(tot, 1e-300)
    r0 = p0 / tot
    r1 = 1.0 - r0
    ll2 = np.sum(np.log(tot))
    n0, n1 = r0.sum(), r1.sum()
    w = np.array([n0 / n, n1 / n])
    mu = np.array([np.sum(r0 * y) / n0, np.sum(r1 * y) / n1])
    sd = np.array([np.sqrt(np.sum(r0 * (y - mu[0]) ** 2) / n0),
                   np.sqrt(np.sum(r1 * (y - mu[1]) ** 2) / n1)])
    sd = np.maximum(sd, 1e-6)
    if np.abs(ll2 - ll_old) < 1e-7 * max(1.0, abs(ll_old)):
        break
    ll_old = ll2

k2 = 5
bic2 = k2 * np.log(n) - 2 * ll2
delta_bic = bic1 - bic2  # positive => mixture preferred

# ---------- Build density comparison over histogram ----------
lo, hi = y.min(), y.max()
edges = np.linspace(lo, hi, 81)
centers = 0.5 * (edges[:-1] + edges[1:])
width = edges[1] - edges[0]
counts, _ = np.histogram(y, bins=edges)
dens = counts / (counts.sum() * width)

hist_df = pd.DataFrame({
    'log1p_runtime': centers,
    'density': dens,
    'bin_width': width
})

grid = np.linspace(lo, hi, 500)
fit_df = pd.concat([
    pd.DataFrame({
        'log1p_runtime': grid,
        'density': npdf(grid, mu1, sd1),
        'Model': f'1-component (BIC={bic1:,.0f})'
    }),
    pd.DataFrame({
        'log1p_runtime': grid,
        'density': w[0] * npdf(grid, mu[0], sd[0]) + w[1] * npdf(grid, mu[1], sd[1]),
        'Model': f'2-component mixture (BIC={bic2:,.0f})'
    })
], ignore_index=True)

verdict = 'SUPPORTED' if delta_bic >= 10 else 'NOT SUPPORTED'
label_df = pd.DataFrame({
    'log1p_runtime': [lo + 0.02 * (hi - lo)],
    'density': [dens.max() * 1.05],
    'label': [f'ΔBIC (1-comp − 2-comp) = {delta_bic:,.1f}  →  {verdict} (threshold 10)\n'
              f'n = {n:,}   weights = {w[0]:.2f} / {w[1]:.2f}   '
              f'means = {mu[0]:.2f} / {mu[1]:.2f}   sds = {sd[0]:.2f} / {sd[1]:.2f}']
})

base = alt.Chart(hist_df).mark_bar(color='#cfd8dc').encode(
    x=alt.X('log1p_runtime:Q', title='log1p(RUNTIME_SECONDS)',
            scale=alt.Scale(domain=[lo, hi], nice=False)),
    y=alt.Y('density:Q', title='Density'),
    tooltip=[alt.Tooltip('log1p_runtime:Q', format='.2f'),
             alt.Tooltip('density:Q', format='.4f')]
)

lines = alt.Chart(fit_df).mark_line(strokeWidth=2.5).encode(
    x='log1p_runtime:Q',
    y='density:Q',
    color=alt.Color('Model:N', title='Fitted model',
                    scale=alt.Scale(range=['#d62728', '#1f77b4']),
                    legend=alt.Legend(orient='top-right')),
    tooltip=['Model:N', alt.Tooltip('density:Q', format='.4f')]
)

text = alt.Chart(label_df).mark_text(
    align='left', baseline='top', fontSize=12, fontWeight='bold', color='black', lineBreak='\n'
).encode(
    x='log1p_runtime:Q',
    y='density:Q',
    text='label:N'
)

chart = (base + lines + text).properties(
    width=700, height=380,
    title='Two-component Gaussian mixture vs single lognormal fit to log1p(RUNTIME_SECONDS)'
).configure_title(fontSize=14)
