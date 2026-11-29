"""Sanity-check local test predictions: distribution, and predictions for the most frequent test strings."""
import pandas as pd
p = pd.read_csv('/home/nucrow/W/HiParis/Hickathon/work/out/pred_test_labelfree_E2.csv')
x = pd.read_csv('/home/nucrow/W/HiParis/Hickathon/Hi!ckathon-Challenge/x_test_final.csv', usecols=['id', 'clean_text', 'source'], engine='pyarrow')
m = x.merge(p, on='id')
tmpl = pd.read_csv('/home/nucrow/W/HiParis/Hickathon/Hi!ckathon-Challenge/y_test_zero.csv', usecols=['id'])
print('rows', len(p), '| ids match template:', set(p.id) == set(tmpl.id), '| columns:', list(p.columns), '| NaNs:', int(p.isna().sum().sum()))
print(p.describe().round(3).T)
top = m.groupby('clean_text').agg(n=('id', 'size'), V=('valence_chunks_weighted_mean', 'mean'), A=('arousal_chunks_weighted_mean', 'mean')).sort_values('n', ascending=False).head(15)
pd.set_option('display.width', 200)
print(top.round(3).to_string())
