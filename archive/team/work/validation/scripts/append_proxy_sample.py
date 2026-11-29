"""Append proxy valence/arousal columns (0..1, chunk-weighted) to sample_x_test.csv.

Usage: python append_proxy_sample.py <sample_x_test.csv> <proxy_labels.parquet> <out.csv>
"""
import sys
import pandas as pd

src, lab_path, out_path = sys.argv[1:4]
df = pd.read_csv(src)
lab = pd.read_parquet(lab_path, columns=['id', 'valence_raw', 'arousal_raw', 'n_chunks', 'errors'])
lab = lab.drop_duplicates('id').set_index('id')
df['proxy_valence'] = (df.id.map(lab.valence_raw) / 8).round(4)
df['proxy_arousal'] = (df.id.map(lab.arousal_raw) / 8).round(4)
df.to_csv(out_path, index=False)
print(out_path, df.shape, 'missing V/A:', int(df.proxy_valence.isna().sum()), int(df.proxy_arousal.isna().sum()),
      'chunk errors:', int(lab.errors.sum()))
print(df.groupby('source')[['proxy_valence', 'proxy_arousal']].agg(['mean', 'std']).round(3))
