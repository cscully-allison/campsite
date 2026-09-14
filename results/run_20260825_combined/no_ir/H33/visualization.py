
import numpy as np
import pandas as pd
import altair as alt

alt.data_transformers.disable_max_rows()

x = df['GPU_UTILIZATION_AVG'].dropna().astype(float)

# --- Empirical quartiles and IQR ---
q1, q2, q3 = np.percentile(x, [25, 50, 75])
iqr = q3 - q1
threshold = 90.0

# --- Histogram of the distribution (binned to 2-pp bins) ---
bins = np.arange(0, 102, 2)
counts, edges = np.histogram(x, bins=bins)
hist = pd.DataFrame({
    'bin_start': edges[:-1],
    'bin_end': edges[1:],
    'count': counts,
})
hist['pct_of_samples'] = 100.0 * hist['count'] / len(x)

hist_chart = alt.Chart(hist).mark_bar(color='#9ecae1').encode(
    x=alt.X('bin_start:Q', title='GPU_UTILIZATION_AVG (percent)', scale=alt.Scale(domain=[0, 100])),
    x2='bin_end:Q',
    y=alt.Y('pct_of_samples:Q', title='Percent of samples'),
    tooltip=[alt.Tooltip('bin_start:Q', title='Bin start'),
             alt.Tooltip('bin_end:Q', title='Bin end'),
             alt.Tooltip('count:Q', title='Samples', format=','),
             alt.Tooltip('pct_of_samples:Q', title='% of samples', format='.2f')]
)

# --- Quartile rules ---
qdf = pd.DataFrame({
    'quartile': ['Q1 (25%)', 'Median (50%)', 'Q3 (75%)'],
    'value': [q1, q2, q3]
})
qrules = alt.Chart(qdf).mark_rule(strokeWidth=2.5, color='#d62728').encode(
    x=alt.X('value:Q'),
    tooltip=[alt.Tooltip('quartile:N'), alt.Tooltip('value:Q', title='Value', format='.2f')]
)
qlabels = alt.Chart(qdf).mark_text(align='left', dx=4, dy=-6, fontSize=11, color='#d62728').encode(
    x=alt.X('value:Q'),
    y=alt.value(10),
    text=alt.Text('label:N')
).transform_calculate(label="datum.quartile + ' = ' + format(datum.value, '.2f')")

# --- IQR span bar drawn near the top of the plot ---
ymax = float(hist['pct_of_samples'].max())
span = pd.DataFrame({
    'q1': [q1], 'q3': [q3], 'iqr': [iqr],
    'y': [ymax * 0.92], 'y2': [ymax * 0.86]
})
iqr_band = alt.Chart(span).mark_rect(color='#d62728', opacity=0.25).encode(
    x='q1:Q', x2='q3:Q', y='y:Q', y2='y2:Q',
    tooltip=[alt.Tooltip('iqr:Q', title='IQR (Q3-Q1)', format='.2f')]
)

verdict = 'SUPPORTED' if iqr >= threshold else 'NOT SUPPORTED'
ann = pd.DataFrame({
    'x': [50.0], 'y': [ymax * 0.99],
    'text': [f'IQR = Q3 - Q1 = {q3:.2f} - {q1:.2f} = {iqr:.2f} pp  |  claim (IQR >= {threshold:.0f} pp): {verdict}']
})
ann_text = alt.Chart(ann).mark_text(fontSize=12, fontWeight='bold', color='black').encode(
    x='x:Q', y='y:Q', text='text:N'
)

chart = (hist_chart + iqr_band + qrules + qlabels + ann_text).properties(
    width=700, height=380,
    title='Distribution of GPU_UTILIZATION_AVG with quartiles: is the IQR at least 90 percentage points?'
)
