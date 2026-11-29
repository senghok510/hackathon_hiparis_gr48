"""Build the evaluation table used by every experiment in work/ssl/.

pool : the ~15k proxy-labelled TRAIN rows (5k val + 10k sample_x_test). Probe labels are drawn from here.
test : the 3,728 proxy-labelled mock TEST rows (y_test_1pct_mock.csv). Only used for scoring.
Columns: id, part, source, V, A, clean_text, 214 provided features, 128 rebuilt tfidf/char-tfidf SVD coords,
v2 indicators (stu_V, stu_A, s6_excl, nproc_aligned, w2v_V, lx_*, r_*) and the v2 label-free scores v2_V, v2_A.
"""
import sys, os
W = '/home/nucrow/W/HiParis/Hickathon/work'
sys.path.insert(0, W)
import numpy as np, pandas as pd
from lexfeat import rule_features
import v2

D = f'{W}/ssl/data'
v5 = pd.read_parquet(f'{W}/validation/val5k_feats.parquet')
v10 = pd.read_parquet(f'{W}/validation/val10k_feats.parquet')
pool = pd.concat([v10, v5]).drop_duplicates('id').dropna(subset=['V_proxy', 'A_proxy'])[['id', 'V_proxy', 'A_proxy']]
pool = pool.rename(columns={'V_proxy': 'V', 'A_proxy': 'A'}).assign(part='pool')
mock = pd.read_csv(f'{W}/validation/y_test_1pct_mock.csv').rename(
    columns={'valence_chunks_weighted_mean': 'V', 'arousal_chunks_weighted_mean': 'A'}).assign(part='test')
lab = pd.concat([pool, mock], ignore_index=True)
ids = set(lab.id)

parts = []
for split in ('train', 'test'):
    f = pd.read_parquet(f'{D}/{split}_feats.parquet', filters=[('id', 'in', list(ids))])
    t = pd.read_parquet(f'{D}/{split}_text.parquet', filters=[('id', 'in', list(ids))])
    lx = pd.read_parquet(f'{W}/cache/{split}_feats.parquet')
    lx = lx[lx.id.isin(ids)][['id'] + [c for c in lx.columns if c.startswith('lx_') or c.startswith('U1_')]]
    parts.append(f.merge(t, on='id').merge(lx, on='id', how='left'))
X = pd.concat(parts, ignore_index=True)
for fam in ('word', 'char'):
    s = pd.read_parquet(f'{W}/cache/tfidf_svd/svd_{fam}.parquet', filters=[('id', 'in', list(ids))])
    X = X.merge(s, on='id', how='left')
df = lab.merge(X, on='id', how='inner')
df['clean_text'] = df.clean_text.fillna('')
rf = rule_features(df); df[list(rf.columns)] = rf
A = v2.load()
df = v2.add_indicators(df, A)
S = v2.Scorer(A)
sc = S.raw_scores(df)
df['v2_V'], df['v2_A'] = sc['V'], sc['A']
print(df.part.value_counts(), df.shape)
print(df.groupby('part')[['V', 'A']].agg(['mean', 'std']))
df.to_parquet(f'{D}/eval_rows.parquet')
