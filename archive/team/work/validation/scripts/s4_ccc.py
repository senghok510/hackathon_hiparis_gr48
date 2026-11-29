"""S4 under CCC: pretend n rows are hand-labelled, fit a stacker, evaluate CCC on the rest.

Prediction post-processing (all use only the n labels + unlabelled predictions):
  raw      model output as is (ridge/GBM shrink toward the mean, which CCC punishes)
  match    affine map so predictions have the labelled rows' mean and SD
  qmatch   ranks mapped onto the labelled rows' empirical distribution
Also: 'E2 + calib only' = label-free E2 ranking, quantile-mapped onto the n labels (no model fitting).
Usage: python s4_ccc.py <feats.parquet>
"""
import sys, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from ccc_eval import ccc, qmap, strategies
warnings.filterwarnings('ignore')

D = pd.read_parquet(sys.argv[1])
D, C = strategies(D)
D['E2_V'], D['E2_A'] = C['E2  label-free ensemble (predict.py)']
drop = {'id', 'clean_text', 'date', 'source', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf',
        'n_chunks', 'nwords', 'set', 'lb'}
feats = [c for c in D.columns if c not in drop and D[c].dtype.kind in 'fiub']
for s in D.source.unique():
    D[f'src_{s}'] = (D.source == s).astype(float); feats.append(f'src_{s}')
F = D[feats].astype(float); F = F.fillna(F.median())
groups = D.clean_text.factorize()[0]; uniq = np.unique(groups)
rng = np.random.default_rng(0)


def fit_predict(kind, tr, te, y):
    if kind == 'ridge':
        m = make_pipeline(QuantileTransformer(output_distribution='normal', n_quantiles=min(200, len(tr))), RidgeCV(alphas=np.logspace(-1, 4, 20)))
    else:
        m = lgb.LGBMRegressor(n_estimators=300 if len(tr) > 1000 else 150, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbose=-1)
    m.fit(F.iloc[tr], y[tr]); return m.predict(F.iloc[te])


def post(p, ytr):
    return {'raw': p, 'match': ytr.mean() + ytr.std() * (p - p.mean()) / p.std(), 'qmatch': qmap(p, np.sort(ytr))}


rows = []
for n in (50, 100, 200, 400, 1000):
    for rep in range(6):
        lab = rng.choice(uniq, size=n, replace=False)
        tr = np.where(np.isin(groups, lab))[0]; te = np.where(~np.isin(groups, lab))[0]
        for k in ('V', 'A'):
            y = D[f'{k}_proxy'].values
            rows.append(dict(n=n, target=k, model='E2 + calib only', how='qmatch', ccc=ccc(qmap(D[f'E2_{k}'].values[te], np.sort(y[tr])), y[te])))
            rows.append(dict(n=n, target=k, model='E2 + calib only', how='match',
                             ccc=ccc(post(D[f'E2_{k}'].values[te], y[tr])['match'], y[te])))
            for kind in ('ridge', 'lgbm'):
                p = fit_predict(kind, tr, te, y)
                for how, q in post(p, y[tr]).items():
                    rows.append(dict(n=n, target=k, model=kind, how=how, ccc=ccc(q, y[te])))
for k in ('V', 'A'):  # ceiling: 5-fold grouped CV, ~8000 labels
    y = D[f'{k}_proxy'].values; pred = {h: np.zeros(len(D)) for h in ('raw', 'match', 'qmatch')}
    for tr, te in GroupKFold(5).split(F, y, groups):
        for h, q in post(fit_predict('lgbm', tr, te, y), y[tr]).items():
            pred[h][te] = q
    for h in pred:
        rows.append(dict(n=8000, target=k, model='lgbm 5-fold', how=h, ccc=ccc(pred[h], y)))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.pivot_table(index=['target', 'model', 'how'], columns='n', values='ccc', aggfunc='mean').round(3).to_string())
