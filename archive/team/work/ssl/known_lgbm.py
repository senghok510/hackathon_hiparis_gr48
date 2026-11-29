"""LightGBM probes (labels from the proxy train pool, as in the old §5 table) under the known-moment protocol."""
import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd, lightgbm as lgb
from evalkit import *
df = load()
tok = df[['id']].merge(pd.read_parquet(f'{D}/tokfeat_base.parquet'), on='id', how='left')
tab = df[['id']].merge(pd.read_parquet(f'{D}/tab_latents.parquet'), on='id', how='left')
pre = df[['id']].merge(pd.read_parquet(f'{D}/pretext_preds.parquet'), on='id', how='left')
meta = {'id', 'part', 'source', 'V', 'A', 'Vr', 'Ar', 'clean_text', 'date'}
PROV = [c for c in pd.read_parquet(f'{D}/test_feats.parquet').columns if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2I = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A'] + [c for c in df.columns if c.startswith(('lx_', 'r_'))]
base = df[PROV + TF + V2I].values
TM = tok[[c for c in tok.columns if c.startswith(('tm_', 'tok_'))]].values
SC = tab[[c for c in tab.columns if c.startswith('scarf64_')]].values
class L:
    def fit(self, X, y):
        n = len(y)
        self.m = lgb.train(dict(objective='regression', learning_rate=0.03, num_leaves=15 if n > 300 else 7,
                                min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=10, verbose=-1, num_threads=12), lgb.Dataset(X, y), 400)
        return self
    def predict(self, X): return self.m.predict(X)
lines = ['== LightGBM probes on proxy pool labels, known-moment CCC on the rescaled mock, n = 200/400/1000 (6 draws)']
for name, X in [('LGBM baseline', base), ('LGBM baseline + tok + scarf64', np.c_[base, TM, SC]),
                ('LGBM baseline + tok + scarf64 + pretext', np.c_[base, TM, SC, pre.drop(columns='id').values])]:
    lines.append(fmt_probe(name, probe(X, df, ns=(200, 400, 1000), k=6, model=L), ns=(200, 400, 1000))); print(lines[-1], flush=True)
open('/home/nucrow/W/HiParis/Hickathon/work/ssl/results_lgbm_known.txt', 'w').write('\n'.join(lines) + '\n')
