"""Rank every single feature as a direct predictor of proxy_valence / proxy_arousal.

Per feature and target:
  ccc_raw    the feature's own values used as the prediction (the literal "direct predictor" score)
  ccc_aff    best CCC after an affine map (= |pearson|, sign flipped if negative; needs the target mean/SD)
  ccc_q      ranks mapped onto the proxy distribution (best monotone map; needs the target distribution)
  spearman / pearson, plus per-source spearman of the best features.
Usage: python feature_rank.py <feats.parquet> [<extra_feats.parquet keyed by id> ...] <out.csv>
"""
import sys, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from ccc_eval import ccc, qmap, strategies
warnings.filterwarnings('ignore')

D = pd.read_parquet(sys.argv[1])
for p in sys.argv[2:-1]:
    E = pd.read_parquet(p); D = D.merge(E, on='id', how='left')
D, C = strategies(D)
for name, (v, a) in C.items():  # also rank the strategy outputs themselves
    tag = name.split()[0]
    if v is not None:
        D[f'strat_{tag}_V'] = v
    D[f'strat_{tag}_A'] = a
skip = {'id', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf', 'n_chunks', 'nwords', 'set'}
cols = [c for c in D.columns if c not in skip and D[c].dtype.kind in 'fiub' and D[c].nunique() > 1]
rows = []
for c in cols:
    x = D[c].astype(float).values
    ok = ~np.isnan(x)
    for k in ('V', 'A'):
        y = D[f'{k}_proxy'].values
        xs, ys = x[ok], y[ok]
        r = np.corrcoef(xs, ys)[0, 1]; rho = pd.Series(xs).corr(pd.Series(ys), method='spearman')
        xq = np.where(ok, x, np.nanmedian(x))
        rows.append(dict(feature=c, target=k, ccc_raw=ccc(x, y), pearson=r, spearman=rho, ccc_aff=abs(r),
                         ccc_q=ccc(qmap(xq if rho >= 0 else -xq, y), y), coverage=ok.mean()))
R = pd.DataFrame(rows)
R.to_csv(sys.argv[-1], index=False)
pd.set_option('display.width', 250)
for k in ('V', 'A'):
    S = R[R.target == k]
    print(f'\n##### {k}: top 15 by ccc_q (best monotone calibration)')
    print(S.sort_values('ccc_q', ascending=False).head(15).drop(columns='target').round(3).to_string(index=False))
    print(f'##### {k}: top 8 by ccc_raw (values used exactly as given)')
    print(S.sort_values('ccc_raw', ascending=False).head(8).drop(columns='target').round(3).to_string(index=False))
    prov = S[~S.feature.str.startswith(('lx_', 'r_', 'g50', 'w2v', 'stu_', 's6_', 'strat_', 'U1', 'tfidf', 'char_tfidf'))]
    print(f'##### {k}: top 8 provided features only, by ccc_q')
    print(prov.sort_values('ccc_q', ascending=False).head(8).drop(columns='target').round(3).to_string(index=False))
