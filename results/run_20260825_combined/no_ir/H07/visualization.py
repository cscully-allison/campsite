
import numpy as np
import pandas as pd
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
from scipy import stats  # noqa  (not used; avoid)

# --- Prepare data -----------------------------------------------------------
d = df[['partition', 'state_simple']].copy()
d['partition'] = d['partition'].astype(str)
d['state_simple'] = d['state_simple'].astype(str)

top5 = d['partition'].value_counts().nlargest(5).index.tolist()
d = d[d['partition'].isin(top5)]

d['is_node_fail'] = (d['state_simple'] == 'NODE_FAIL').astype(int)

agg = (d.groupby('partition')
         .agg(n_jobs=('is_node_fail', 'size'), n_node_fail=('is_node_fail', 'sum'))
         .reset_index())
agg['proportion'] = agg['n_node_fail'] / agg['n_jobs']

# Wilson 95% CIs for each partition proportion
lo, hi = proportion_confint(agg['n_node_fail'], agg['n_jobs'], alpha=0.05, method='wilson')
agg['ci_low'] = lo
agg['ci_high'] = hi
agg['pct'] = agg['proportion'] * 100
agg['ci_low_pct'] = agg['ci_low'] * 100
agg['ci_high_pct'] = agg['ci_high'] * 100

# Chi-square test of independence (partition x NODE_FAIL) via statsmodels
table = np.column_stack([agg['n_node_fail'].values,
                         (agg['n_jobs'] - agg['n_node_fail']).values])
chi2_res = sm.stats.Table(table).test_nominal_association()
overall = d['is_node_fail'].mean() * 100
subtitle = ("Chi-square test of independence: chi2 = %.1f, df = %d, p = %s"
            % (chi2_res.statistic, chi2_res.df,
               ("%.3g" % chi2_res.pvalue) if chi2_res.pvalue >= 1e-300 else "< 1e-300"))

agg['label'] = agg['pct'].map(lambda v: f"{v:.3f}%")

base = alt.Chart(agg)

bars = base.mark_bar(color='#4c78a8').encode(
    x=alt.X('partition:N', sort='-y', title='Partition (top 5 by record count)'),
    y=alt.Y('pct:Q', title='NODE_FAIL jobs (% of partition records)'),
    tooltip=[alt.Tooltip('partition:N', title='Partition'),
             alt.Tooltip('n_jobs:Q', title='Total jobs', format=','),
             alt.Tooltip('n_node_fail:Q', title='NODE_FAIL jobs', format=','),
             alt.Tooltip('pct:Q', title='NODE_FAIL %', format='.4f'),
             alt.Tooltip('ci_low_pct:Q', title='95% CI low', format='.4f'),
             alt.Tooltip('ci_high_pct:Q', title='95% CI high', format='.4f')]
)

errorbars = base.mark_rule(strokeWidth=2, color='black').encode(
    x=alt.X('partition:N', sort='-y'),
    y=alt.Y('ci_low_pct:Q'),
    y2=alt.Y2('ci_high_pct:Q')
)

labels = base.mark_text(dy=-8, fontSize=11).encode(
    x=alt.X('partition:N', sort='-y'),
    y=alt.Y('ci_high_pct:Q'),
    text=alt.Text('label:N')
)

overall_rule = alt.Chart(pd.DataFrame({'y': [overall]})).mark_rule(
    color='red', strokeDash=[5, 4]).encode(y='y:Q')

chart = (bars + errorbars + labels + overall_rule).properties(
    width=420, height=320,
    title=alt.TitleParams(
        text='NODE_FAIL rate differs by partition (top 5 partitions)',
        subtitle=[subtitle,
                  f'Red dashed line = pooled NODE_FAIL rate ({overall:.3f}%); '
                  'black rules = Wilson 95% CIs']
    )
)
