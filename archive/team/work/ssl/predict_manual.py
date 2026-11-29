"""Full-test prediction trained on the 622 manual V/A annotations (../manual_V_A_annotation.csv).

Features (all label-free, available for every test row): provided 214 + rebuilt TF-IDF SVD 128 + v2 indicators 30
(data/full_base.parquet, build_full.py) + token-transformer features tm_*/tok_* 264 (box extract_tok.py --all,
exported as data/tokfeat_base_all_tm16.parquet with tm_* in float16; the training rows are rounded the same way).
The pretext block is left out: the manual rows were not held out of pretext training, the hidden-test rows were.
Preprocessing = evalkit.prep (median impute, quantile-normal, standardise; fitted on the proxy-pool rows' FEATURES only).

Models on the raw manual labels: RidgeCV (GCV) and LightGBM (7 leaves, 300 rounds, lr 0.03). Blend weight chosen by
10-fold CV Pearson on the manual labels (out-of-fold predictions, z-scored). Each component is standardised over
all 372,812 test rows, blended, and the blend is mapped affinely onto the known hidden-test moments
(V 0.485 / 0.081, A 0.518 / 0.079) over all test rows. The manual labels' own mean/SD never reach the output.

Writes LOCAL files only (never submits):
  ../out/pred_test_manual_blend.csv           template format
  data/full_manual_components.parquet         id + ridge/lgbm components per target (z over the test set)
"""
import sys
W = '/home/nucrow/W/HiParis/Hickathon/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/ssl')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.model_selection import KFold
from evalkit import TARGET, ALPHAS, ccc, known, RESCALED, D

OUT = f'{W}/out/pred_test_manual_blend.csv'
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
ev = pd.read_parquet(f'{D}/eval_rows.parquet')
man = pd.read_parquet(f'{D}/manual_rows.parquet').reset_index(drop=True)
full = pd.read_parquet(f'{D}/full_base.parquet')
BASE = [c for c in full.columns if c not in ('id', 'source')]
tok_lab = pd.concat([pd.read_parquet(f'{D}/tokfeat_base.parquet'),
                     pd.read_parquet(f'{D}/manual/tokfeat_base_manual.parquet')]).drop_duplicates('id')
tok_all = pd.read_parquet(f'{D}/tokfeat_base_all_tm16.parquet')
TM = [c for c in tok_all.columns if c.startswith(('tm_', 'tok_'))]
assert len(TM) == 264 and set(TM) <= set(tok_lab.columns)
print('features:', len(BASE), 'baseline +', len(TM), 'token', flush=True)


def mat(rows, tok):
    r = rows[['id']].merge(tok[['id'] + TM], on='id', how='left')
    assert r[TM[0]].notna().mean() > 0.999, 'token features missing'
    T = r[TM].values.astype(np.float64)
    tm = np.array([c.startswith('tm_') for c in TM])
    T[:, tm] = T[:, tm].astype(np.float16).astype(np.float64)       # same precision as the test export
    return np.c_[rows[BASE].values.astype(np.float64), T]


Xpool = mat(ev[ev.part == 'pool'], tok_lab)
Xpool = np.where(np.isfinite(Xpool), Xpool, np.nan)
med = np.nanmedian(Xpool, 0)
fill = lambda X: np.where(np.isfinite(X), X, med)
qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=10**6, random_state=0).fit(fill(Xpool))
sc = StandardScaler().fit(qt.transform(fill(Xpool)))
prep = lambda X: np.nan_to_num(sc.transform(qt.transform(fill(X))))
Xm = prep(mat(man, tok_lab))


def lgbm_fit(X, y):
    return lgb.train(dict(objective='regression', learning_rate=0.03, num_leaves=7, min_data_in_leaf=15,
                          feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                          num_threads=8, seed=0, deterministic=True, force_row_wise=True), lgb.Dataset(X, y), 300)


models, wts = {}, {}
for t in 'VA':
    y = man[t].values
    oof = {'ridge': np.zeros(len(y)), 'lgbm': np.zeros(len(y))}
    for a, b in KFold(10, shuffle=True, random_state=1).split(Xm):
        oof['ridge'][b] = RidgeCV(alphas=ALPHAS).fit(Xm[a], y[a]).predict(Xm[b])
        oof['lgbm'][b] = lgbm_fit(Xm[a], y[a]).predict(Xm[b])
    zo = {k: (v - v.mean()) / v.std() for k, v in oof.items()}
    grid = [(w, np.corrcoef(w * zo['ridge'] + (1 - w) * zo['lgbm'], y)[0, 1]) for w in np.linspace(0, 1, 11)]
    w, r = max(grid, key=lambda g: g[1])
    wts[t] = w
    rid = RidgeCV(alphas=ALPHAS).fit(Xm, y)
    models[t] = (rid, lgbm_fit(Xm, y))
    print(f'{t}: 10-fold CV r on manual: ridge {np.corrcoef(oof["ridge"], y)[0, 1]:.3f} (alpha {rid.alpha_:.0f}), '
          f'lgbm {np.corrcoef(oof["lgbm"], y)[0, 1]:.3f}; blend weight ridge {w:.1f} / lgbm {1 - w:.1f} -> CV r {r:.3f}',
          flush=True)

# ---- predict all test rows in chunks
comp = {f'{t}_{k}': np.zeros(len(full)) for t in 'VA' for k in ('ridge', 'lgbm')}
for a in range(0, len(full), 50000):
    Xc = prep(mat(full.iloc[a:a + 50000], tok_all))
    for t in 'VA':
        comp[f'{t}_ridge'][a:a + len(Xc)] = models[t][0].predict(Xc)
        comp[f'{t}_lgbm'][a:a + len(Xc)] = models[t][1].predict(Xc)
    print('predicted', a + len(Xc), flush=True)
comp = {k: (v - v.mean()) / v.std() for k, v in comp.items()}
cdf = pd.DataFrame({'id': full.id.values, **comp})
cdf.to_parquet(f'{D}/full_manual_components.parquet')
out = pd.DataFrame({'id': full.id.values})
for t in 'VA':
    bl = wts[t] * comp[f'{t}_ridge'] + (1 - wts[t]) * comp[f'{t}_lgbm']
    out[COL[t]] = np.clip(known(bl, t), 0, 1)
out.to_csv(OUT, index=False)
print('wrote', OUT, len(out))
print(out.drop(columns='id').agg(['mean', 'std', 'min', 'max']).round(4).to_string())

# ---- mock check (each column as written; also each component alone, mapped over all test rows)
mock = pd.read_csv(RESCALED).merge(full[['id', 'source']], on='id')
mi = pd.Series(np.arange(len(full)), index=full.id.values).loc[mock.id].values
for t in 'VA':
    y = mock[COL[t]].values; src = mock.source.values
    p = out[COL[t]].values[mi]
    per = ' '.join(f'{s[:3]} {ccc(p[src == s], y[src == s]):.3f}' for s in sorted(set(src)))
    print(f'{t} mock CCC: blend {ccc(p, y):.3f} [{per}] | ridge {ccc(known(comp[f"{t}_ridge"], t)[mi], y):.3f} '
          f'| lgbm {ccc(known(comp[f"{t}_lgbm"], t)[mi], y):.3f}')
