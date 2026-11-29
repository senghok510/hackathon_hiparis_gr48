"""S4 simulation: pretend a small subset of the validation set was hand-labelled, fit a stacker on it,
and evaluate on the remaining rows (grouped by text so identical strings never straddle the split)."""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, '/tmp/claude-1000/-home-nucrow-W-HiParis-Hickathon/8ad4f59a-1878-4657-8e9c-0a239cadaa29/scratchpad/scripts')
import numpy as np, pandas as pd, warnings
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from evalkit import spearman, SP
from composites import composite, VAL_SIGNS, ARO_SIGNS
warnings.filterwarnings('ignore')

v = pd.read_parquet(f'{SP}/val/val.parquet'); X = pd.read_parquet(f'{SP}/val/val_lex.parquet')
extra = [pd.read_parquet(p) for p in sys.argv[1:]]  # optional extra feature frames (e.g. GloVe projections, students)
D = pd.concat([v, X] + extra, axis=1)
cV, _ = composite(D, VAL_SIGNS); cA, _ = composite(D, ARO_SIGNS)
D['U1_V'] = np.where(D.r_proc_short > 0, 0.0, cV); D['U1_A'] = cA
drop = {'id', 'clean_text', 'date', 'source', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf', 'n_chunks', 'nwords', 'lb'}
feats = [c for c in D.columns if c not in drop]
for s in D.source.unique():
    D[f'src_{s}'] = (D.source == s).astype(float); feats.append(f'src_{s}')
F = D[feats].astype(float).fillna(D[feats].median(numeric_only=True))
groups = D.clean_text.factorize()[0]
rng = np.random.default_rng(0)
uniq = np.unique(groups)


def fit_predict(kind, tr, te, y):
    if kind == 'ridge':
        m = make_pipeline(QuantileTransformer(output_distribution='normal', n_quantiles=min(200, len(tr))), RidgeCV(alphas=np.logspace(-1, 4, 20)))
    elif kind == 'ridge_U1only':
        m = RidgeCV(alphas=np.logspace(-3, 3, 10)); cols = ['U1_V', 'U1_A', 'r_proc_short', 'r_nwords_log'] + [c for c in feats if c.startswith('src_')]
        m.fit(F.iloc[tr][cols], y[tr]); return m.predict(F.iloc[te][cols])
    else:
        m = lgb.LGBMRegressor(n_estimators=300 if len(tr) > 1000 else 150, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbose=-1)
    m.fit(F.iloc[tr], y[tr]); return m.predict(F.iloc[te])


rows = []
for n in (100, 200, 400, 1000):
    for rep in range(8):
        lab_groups = rng.choice(uniq, size=n, replace=False)
        tr = np.where(np.isin(groups, lab_groups))[0]; te = np.where(~np.isin(groups, lab_groups))[0]
        for k in ('V', 'A'):
            y = D[f'{k}_proxy'].values
            for kind in ('ridge_U1only', 'ridge', 'lgbm'):
                p = fit_predict(kind, tr, te, y)
                rows.append(dict(n=n, rep=rep, target=k, model=kind, spearman=spearman(p, y[te]), pearson=np.corrcoef(p, y[te])[0, 1],
                                 rmse_proxy=np.sqrt(np.mean((p - y[te]) ** 2))))
# upper bound: 5-fold grouped CV on everything
for k in ('V', 'A'):
    y = D[f'{k}_proxy'].values; pred = np.zeros(len(D))
    for tr, te in GroupKFold(5).split(F, y, groups):
        pred[te] = fit_predict('lgbm', tr, te, y)
    rows.append(dict(n=4000, rep=0, target=k, model='lgbm (5-fold, ~4000 labels)', spearman=spearman(pred, y), pearson=np.corrcoef(pred, y)[0, 1], rmse_proxy=np.sqrt(np.mean((pred - y) ** 2))))
R = pd.DataFrame(rows)
print(R.groupby(['target', 'model', 'n'])[['spearman', 'pearson', 'rmse_proxy']].mean().round(3).to_string())
for k in ('V', 'A'):
    print(k, 'U1 label-free composite: spearman %.3f | constant-mean RMSE on proxy scale %.3f' % (spearman(D[f'U1_{k}'], D[f'{k}_proxy']), D[f'{k}_proxy'].std()))
