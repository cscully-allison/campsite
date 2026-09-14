
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

alt.data_transformers.disable_max_rows()

# --- 1. Daily job counts ---
daily = (df.groupby('QUEUED_DATE_ID')
           .size()
           .reset_index(name='n_jobs'))

# parse date id -> datetime for a proper time axis
daily['date'] = pd.to_datetime(daily['QUEUED_DATE_ID'].astype(str), format='%Y%m%d')

mean_c = daily['n_jobs'].mean()
var_c = daily['n_jobs'].var(ddof=1)
vmr = var_c / mean_c                      # variance-to-mean ratio (dispersion index)

# --- 2. Formal overdispersion model: Negative Binomial vs Poisson (intercept only) ---
y = daily['n_jobs'].values
X = np.ones((len(y), 1))

pois = sm.GLM(y, X, family=sm.families.Poisson()).fit()
# Cameron & Trivedi auxiliary OLS regression test for overdispersion:
# (y - mu)^2 - y = alpha * mu^2  + error   -> test alpha > 0
mu = pois.mu
aux_y = ((y - mu) ** 2 - y) / mu
aux_X = sm.add_constant(mu, has_constant='add')
aux = sm.OLS(aux_y, aux_X).fit()
alpha_hat = aux.params[1]
alpha_t = aux.tvalues[1]
alpha_p = aux.pvalues[1]

# Pearson dispersion from the Poisson fit
pearson_disp = pois.pearson_chi2 / pois.df_resid

# --- 3. Bootstrap CI for the variance-to-mean ratio ---
rng = np.random.default_rng(0)
boot = np.empty(2000)
for i in range(2000):
    s = rng.choice(y, size=len(y), replace=True)
    boot[i] = s.var(ddof=1) / s.mean()
lo, hi = np.percentile(boot, [2.5, 97.5])

summary = pd.DataFrame({
    'label': ['Variance-to-mean ratio (VMR)'],
    'vmr': [vmr],
    'lo': [lo],
    'hi': [hi],
    'mean_c': [mean_c],
    'var_c': [var_c],
    'pearson_disp': [pearson_disp],
    'alpha_hat': [alpha_hat],
    'alpha_p': [alpha_p]
})

# ---------------- Panel A: daily counts over time with mean & Poisson band -------------
band = pd.DataFrame({
    'date': [daily['date'].min(), daily['date'].max()],
    'mean_c': [mean_c, mean_c],
    'lo_pois': [max(mean_c - 2*np.sqrt(mean_c), 0)] * 2,
    'hi_pois': [mean_c + 2*np.sqrt(mean_c)] * 2
})

pts = alt.Chart(daily).mark_point(size=18, opacity=0.6, color='#3b6fb6').encode(
    x=alt.X('date:T', title='Queued date'),
    y=alt.Y('n_jobs:Q', title='Jobs queued per day', scale=alt.Scale(type='log')),
    tooltip=[alt.Tooltip('QUEUED_DATE_ID:O', title='Date ID'),
             alt.Tooltip('n_jobs:Q', title='Jobs')]
)

mean_line = alt.Chart(band).mark_line(color='black', strokeDash=[4, 3]).encode(
    x='date:T', y='mean_c:Q'
)

pois_band = alt.Chart(band).mark_area(opacity=0.25, color='orange').encode(
    x='date:T', y='lo_pois:Q', y2='hi_pois:Q'
)

panelA = (pois_band + mean_line + pts).properties(
    width=430, height=250,
    title=f'A. Daily queued-job counts vs Poisson expectation (mean±2√mean, orange band)'
)

# ---------------- Panel B: VMR estimate with bootstrap CI vs threshold of 5 ------------
base = alt.Chart(summary)

ci = base.mark_rule(size=4, color='#3b6fb6').encode(
    y=alt.Y('label:N', title=None),
    x=alt.X('lo:Q', title='Variance / mean  (log scale)',
            scale=alt.Scale(type='log')),
    x2='hi:Q'
)

pt = base.mark_point(size=140, filled=True, color='#1f3f7a').encode(
    y='label:N',
    x='vmr:Q',
    tooltip=[alt.Tooltip('vmr:Q', title='VMR', format='.1f'),
             alt.Tooltip('lo:Q', title='CI low', format='.1f'),
             alt.Tooltip('hi:Q', title='CI high', format='.1f'),
             alt.Tooltip('mean_c:Q', title='mean count', format='.1f'),
             alt.Tooltip('var_c:Q', title='variance', format='.1f'),
             alt.Tooltip('pearson_disp:Q', title='Poisson Pearson dispersion', format='.1f'),
             alt.Tooltip('alpha_p:Q', title='overdispersion test p', format='.3g')]
)

thresholds = pd.DataFrame({
    'x': [1.0, 5.0],
    'lab': ['Poisson (VMR = 1)', 'Hypothesis threshold (VMR = 5)']
})
thr_rules = alt.Chart(thresholds).mark_rule(strokeDash=[5, 4], color='red').encode(
    x='x:Q'
)
thr_text = alt.Chart(thresholds).mark_text(align='left', dx=4, dy=-40, color='red',
                                           fontSize=10).encode(
    x='x:Q', text='lab:N'
)

panelB = (ci + pt + thr_rules + thr_text).properties(
    width=430, height=120,
    title=(f'B. VMR = {vmr:,.1f} (95% bootstrap CI {lo:,.1f}–{hi:,.1f}); '
           f'NB overdispersion test alpha={alpha_hat:.3f}, p={alpha_p:.2g}')
)

chart = alt.vconcat(panelA, panelB).properties(
    title='Overdispersion of daily queued-job counts (variance ≫ 5 × mean?)'
).resolve_scale(x='independent')
