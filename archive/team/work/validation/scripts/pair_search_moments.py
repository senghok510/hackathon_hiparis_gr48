"""Two-feature search when the hidden targets' moments are known.

Hidden test moments: V mean 0.485 sd 0.081, A mean 0.518 sd 0.079. A prediction is mapped onto them with
p' = m + s * (p - mean(p)) / sd(p). When the prediction's moments equal the target's, Lin's CCC equals Pearson r,
so the search maximises the Pearson r of the two-feature linear combination. Rank and shape still matter, because
Pearson is not rank-invariant.

Protocol (no mock labels are used for selection):
  - Each feature is rank-normalised with a QuantileTransformer fit on the 15k proxy-labelled TRAIN rows.
  - Every pair's OLS R is found in closed form on those 15k rows. The top pairs are refit by OLS.
  - The refit pairs are scored on the 3,728 mock test rows (y_test_1pct_mock_rescaled.csv), with predictions
    affinely mapped onto the known moments using the prediction's own mean and sd on those rows.
  - Output shapes compared: 'lin' (affine of the OLS output), 'qmap' (OLS output quantile-mapped onto the proxy
    train label distribution) and 'iso' (isotonic regression of the train labels on the OLS output). Each is then
    affinely mapped onto the moments.
  - The pair with the best mock score is also listed. That one is chosen on the evaluation set, so it is optimistic.

Usage: python pair_search_moments.py <out_prefix>
"""
import sys, os, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from scipy.stats import rankdata
from ccc_eval import ccc
warnings.filterwarnings('ignore')

V = '/home/nucrow/W/HiParis/Hickathon/work/validation'
MOM = {'V': (0.485, 0.081), 'A': (0.518, 0.079)}
OWN = ('lx_', 'r_', 'g50_', 'w2v_', 'stu_', 's6_')
TOPK = 60
out = sys.argv[1]

tf = pd.read_parquet(f'{V}/val_tfidf_svd.parquet')
L = pd.concat([pd.read_parquet(f'{V}/val10k_feats.parquet'), pd.read_parquet(f'{V}/val5k_feats.parquet')])
L = L.drop_duplicates('id').merge(tf, on='id', how='left').reset_index(drop=True)
M = pd.read_parquet(f'{V}/mock3728_feats.parquet').merge(pd.read_parquet(f'{V}/mock3728_tfidf_svd.parquet'), on='id')
skip = {'id', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf', 'n_chunks', 'nwords', 'set'}
cols = [c for c in L.columns if c in M.columns and c not in skip and L[c].dtype.kind in 'fiub'
        and L[c].nunique() > 2 and not c.startswith(('strat_', 'U1_'))]
med = L[cols].median()
XL, XM = L[cols].fillna(med).values.astype(float), M[cols].fillna(med).values.astype(float)
qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, subsample=10**9).fit(XL)
ZL, ZM = qt.transform(XL), qt.transform(XM)
own = np.array([c.startswith(OWN) for c in cols])
print(f'{len(cols)} candidate features ({(~own).sum()} provided/rebuilt, {own.sum()} ours); train {len(L)}, mock {len(M)}')


def to_moments(p, k):
    m, s = MOM[k]
    return m + s * (p - p.mean()) / p.std()


def qmap(p, ref):
    r = (rankdata(p) - 0.5) / len(p)   # average ranks, so ties stay tied
    return np.quantile(ref, r)


def score(i, j, k):
    y = L[f'{k}_proxy'].values
    cols_ = [i] if j is None else [i, j]
    Xa = np.c_[np.ones(len(L)), ZL[:, cols_]]
    beta = np.linalg.lstsq(Xa, y, rcond=None)[0]
    p = np.c_[np.ones(len(M)), ZM[:, cols_]] @ beta
    t = M[f'{k}_proxy'].values
    iso = IsotonicRegression(out_of_bounds='clip').fit(Xa @ beta, y)   # monotone reshaping learnt on train
    lin, qm, io = to_moments(p, k), to_moments(qmap(p, y), k), to_moments(iso.predict(p), k)
    return dict(w1=beta[1], w2=beta[2] if j is not None else np.nan,
                ccc_lin=ccc(lin, t), ccc_qmap=ccc(qm, t), ccc_iso=ccc(io, t),
                spearman=pd.Series(p).corr(pd.Series(t), method='spearman'))


res = []
for k in ('V', 'A'):
    y = L[f'{k}_proxy'].values
    Za = (ZL - ZL.mean(0)) / (ZL.std(0) + 1e-12); yz = (y - y.mean()) / y.std()
    r = Za.T @ yz / len(y)
    C = np.corrcoef(Za, rowvar=False)
    R2 = (r[:, None] ** 2 + r[None, :] ** 2 - 2 * r[:, None] * r[None, :] * C) / np.clip(1 - C ** 2, 1e-6, None)
    R2[np.abs(C) > 0.98] = -1
    np.fill_diagonal(R2, r ** 2)
    iu = np.triu_indices(len(cols), 1)
    for fam, mask in (('all', np.ones(len(cols), bool)), ('provided', ~own)):
        ok = mask[iu[0]] & mask[iu[1]]
        vals = np.where(ok, R2[iu], -2)
        for rank, o in enumerate(np.argsort(-vals)[:TOPK]):
            i, j = iu[0][o], iu[1][o]
            res.append(dict(target=k, family=fam, sel_rank=rank + 1, f1=cols[i], f2=cols[j],
                            R_train=np.sqrt(R2[i, j]), **score(i, j, k)))
        for i in np.argsort(-np.where(mask, np.abs(r), -1))[:5]:
            res.append(dict(target=k, family=fam, sel_rank=0, f1=cols[i], f2='(single)', R_train=abs(r[i]),
                            **score(i, None, k)))
R = pd.DataFrame(res)

# previous two-feature pairs as baselines
prev = {'A': [('native_exclamation_sentence_fraction', 'tfidf_svd_02')],
        'V': [('stu_V', 'native_titlecase_word_fraction'), ('nrc_V_q10', 'native_negations_density')]}
base = [dict(target=k, family='previous', sel_rank=-1, f1=a, f2=b, **score(cols.index(a), cols.index(b), k))
        for k in prev for a, b in prev[k]]
R = pd.concat([R, pd.DataFrame(base)], ignore_index=True)
R.to_csv(out + '.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
show = ['family', 'sel_rank', 'f1', 'f2', 'R_train', 'ccc_lin', 'ccc_qmap', 'ccc_iso', 'spearman', 'w1', 'w2']
for k in ('V', 'A'):
    S = R[R.target == k]
    print(f'\n===== {k} =====')
    print('previous pairs:'); print(S[S.family == 'previous'][show].round(3).to_string(index=False))
    for fam in ('all', 'provided'):
        F = S[S.family == fam]
        print(f'\n[{fam}] chosen on train (top 10 by train R) and best single features:')
        print(F[F.sel_rank.between(0, 10)].sort_values('sel_rank')[show].round(3).to_string(index=False))
        b = F[F.sel_rank > 0].sort_values('ccc_lin', ascending=False).head(3)
        print(f'[{fam}] best on mock among the top {TOPK} train pairs (chosen on the evaluation set, optimistic):')
        print(b[show].round(3).to_string(index=False))
