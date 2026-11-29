"""Best single features and best two-feature linear combinations for proxy_valence / proxy_arousal.

Features are rank-normal transformed (robust to scale and monotone nonlinearity). The OLS R of every pair is
computed in closed form from the correlation matrix, R^2 = (a^2 + b^2 - 2ab c) / (1 - c^2). Pairs are chosen
on a random half (grouped by text) and their fitted 2-feature model is scored on the other half with
Pearson and CCC (predictions matched to the selection half's label mean/SD).
Composite strategy outputs (strat_*, U1_*) are excluded; model-based single features (stu_*, s6_excl) are kept
but tagged.
Usage: python pair_search.py <feats.parquet> [<extra keyed by id> ...] <out_prefix>
"""
import sys, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from composites import robust_z
from ccc_eval import ccc
warnings.filterwarnings('ignore')

D = pd.read_parquet(sys.argv[1])
for p in sys.argv[2:-1]:
    D = D.merge(pd.read_parquet(p), on='id', how='left')
out = sys.argv[-1]
skip = {'id', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf', 'n_chunks', 'nwords', 'set'}
cols = [c for c in D.columns if c not in skip and D[c].dtype.kind in 'fiub' and D[c].nunique() > 2
        and not c.startswith(('strat_', 'U1_'))]
import os
if os.environ.get('PROVIDED_ONLY'):  # organizers' columns (+ the rebuilt tfidf families) only, none of ours
    cols = [c for c in cols if not c.startswith(('lx_', 'r_', 'g50_', 'w2v_', 'stu_', 's6_'))]
Z = pd.DataFrame({c: robust_z(D[c].astype(float).fillna(D[c].median())).values for c in cols})
g = D.clean_text.factorize()[0]
rng = np.random.default_rng(1); sel_groups = rng.random(g.max() + 1) < 0.5
A_, B_ = sel_groups[g], ~sel_groups[g]
res = []
for k in ('V', 'A'):
    y = D[f'{k}_proxy'].values
    Za = Z[A_].values; ya = y[A_]
    Za = (Za - Za.mean(0)) / (Za.std(0) + 1e-12); yz = (ya - ya.mean()) / ya.std()
    r = Za.T @ yz / len(ya)                      # feature-target correlations (selection half)
    Cm = np.corrcoef(Za, rowvar=False)
    num = r[:, None] ** 2 + r[None, :] ** 2 - 2 * r[:, None] * r[None, :] * Cm
    R2 = num / np.clip(1 - Cm ** 2, 1e-6, None); np.fill_diagonal(R2, r ** 2)
    R2[np.abs(Cm) > 0.98] = -1; np.fill_diagonal(R2, r ** 2)
    iu = np.triu_indices(len(cols), 1)
    order = np.argsort(-R2[iu])[:15]
    for rank, o in enumerate(order):
        i, j = iu[0][o], iu[1][o]
        Xa = np.c_[np.ones(A_.sum()), Z.iloc[:, [i, j]].values[A_]]; beta = np.linalg.lstsq(Xa, ya, rcond=None)[0]
        Xb = np.c_[np.ones(B_.sum()), Z.iloc[:, [i, j]].values[B_]]; p = Xb @ beta
        pm = ya.mean() + ya.std() * (p - p.mean()) / p.std()
        res.append(dict(target=k, rank=rank + 1, f1=cols[i], f2=cols[j], R_select=np.sqrt(R2[i, j]),
                        pearson_heldout=np.corrcoef(p, y[B_])[0, 1], ccc_heldout_matched=ccc(pm, y[B_]),
                        w1=beta[1], w2=beta[2]))
    for i in np.argsort(-np.abs(r))[:5]:
        res.append(dict(target=k, rank=0, f1=cols[i], f2='(single)', R_select=abs(r[i]),
                        pearson_heldout=abs(np.corrcoef(Z.iloc[:, i].values[B_], y[B_])[0, 1])))
R = pd.DataFrame(res)
R.to_csv(out + '.csv', index=False)
pd.set_option('display.width', 250)
for k in ('V', 'A'):
    print(f'\n### {k}: top single features (|r| on rank-normal scale) and top pairs')
    print(R[R.target == k].drop(columns='target').round(3).to_string(index=False))
