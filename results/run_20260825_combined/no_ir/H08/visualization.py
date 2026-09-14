
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm

# ---- Prepare data -------------------------------------------------------
d = df[['partition', 'hour', 'state_simple']].copy()
d['partition'] = d['partition'].astype(str)
d['hour'] = pd.to_numeric(d['hour'], errors='coerce')
d['state_simple'] = d['state_simple'].astype(str)
d = d.dropna(subset=['partition', 'hour', 'state_simple'])
d['hour'] = d['hour'].astype(int)

# Outcome: TIMEOUT vs not
d['timeout'] = (d['state_simple'] == 'TIMEOUT').astype(int)

# Keep partitions with enough data for stable estimation, and require both outcomes
counts = d.groupby('partition')['timeout'].agg(['size', 'sum'])
keep = counts[(counts['size'] >= 500) & (counts['sum'] > 0) & (counts['sum'] < counts['size'])].index
d = d[d['partition'].isin(keep)].copy()

# Reference level = most common partition
ref = d['partition'].value_counts().idxmax()

# Subsample for tractable fitting (stratification preserved by random sample)
if len(d) > 400000:
    d = d.sample(n=400000, random_state=0)
    # ensure reference partition still present
    if ref not in set(d['partition']):
        ref = d['partition'].value_counts().idxmax()

# ---- Design matrix: partition dummies + hour dummies ---------------------
part_d = pd.get_dummies(d['partition'], prefix='part', drop_first=False).drop(
    columns=[f'part_{ref}'], errors='ignore')
hour_d = pd.get_dummies(d['hour'].astype(int), prefix='hour', drop_first=True)

X = pd.concat([part_d, hour_d], axis=1).astype(float)
X = sm.add_constant(X, has_constant='add')
y = d['timeout'].astype(float).values

model = sm.Logit(y, X)
res = model.fit(method='bfgs', maxiter=500, disp=False)

ci = res.conf_int(alpha=0.05)
ci.columns = ['ci_low', 'ci_high']
coefs = pd.DataFrame({
    'term': res.params.index,
    'coef': res.params.values,
    'pval': res.pvalues.values,
    'ci_low': ci['ci_low'].values,
    'ci_high': ci['ci_high'].values,
})

# Keep only partition coefficients
pc = coefs[coefs['term'].str.startswith('part_')].copy()
pc['partition_name'] = pc['term'].str.replace('^part_', '', regex=True)
pc['significant'] = np.where(
    (pc['ci_low'] > 0) | (pc['ci_high'] < 0),
    'CI excludes 0', 'CI includes 0')
pc['odds_ratio'] = np.exp(pc['coef'])
pc = pc.sort_values('coef')

n_sig = int((pc['significant'] == 'CI excludes 0').sum())
title_txt = (f"Logistic regression: P(TIMEOUT) ~ partition + hour  |  "
             f"{n_sig} of {len(pc)} partition coefficients have 95% CI excluding 0 "
             f"(reference partition = '{ref}')")

base = alt.Chart(pc)

bars = base.mark_point(filled=True, size=70).encode(
    x=alt.X('coef:Q', title='Log-odds coefficient (vs reference partition)'),
    y=alt.Y('partition_name:N', sort=pc['partition_name'].tolist(),
            title='Partition'),
    color=alt.Color('significant:N',
                    scale=alt.Scale(domain=['CI excludes 0', 'CI includes 0'],
                                    range=['#d62728', '#9e9e9e']),
                    title='95% CI'),
    tooltip=[alt.Tooltip('partition_name:N', title='partition'),
             alt.Tooltip('coef:Q', format='.3f'),
             alt.Tooltip('ci_low:Q', format='.3f'),
             alt.Tooltip('ci_high:Q', format='.3f'),
             alt.Tooltip('odds_ratio:Q', format='.3f'),
             alt.Tooltip('pval:Q', format='.3g')]
)

errbars = base.mark_rule(strokeWidth=2).encode(
    x='ci_low:Q',
    x2='ci_high:Q',
    y=alt.Y('partition_name:N', sort=pc['partition_name'].tolist()),
    color=alt.Color('significant:N',
                    scale=alt.Scale(domain=['CI excludes 0', 'CI includes 0'],
                                    range=['#d62728', '#9e9e9e']),
                    legend=None)
)

zero = alt.Chart(pd.DataFrame({'x': [0.0]})).mark_rule(
    color='black', strokeDash=[4, 4]).encode(x='x:Q')

chart = (errbars + bars + zero).properties(
    width=520,
    height=max(300, 18 * len(pc)),
    title=title_txt
)
