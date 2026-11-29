"""Which ~300 rows should the team hand-label? Compare selection schemes for the S4 stacker."""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, '/tmp/claude-1000/-home-nucrow-W-HiParis-Hickathon/8ad4f59a-1878-4657-8e9c-0a239cadaa29/scratchpad/scripts')
import numpy as np, pandas as pd, warnings
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from evalkit import spearman, SP
from composites import composite, VAL_SIGNS, ARO_SIGNS
warnings.filterwarnings('ignore')

v = pd.read_parquet(f'{SP}/val/val.parquet'); X = pd.read_parquet(f'{SP}/val/val_lex.parquet')
D = pd.concat([v, X], axis=1)
cV, _ = composite(D, VAL_SIGNS); cA, _ = composite(D, ARO_SIGNS)
D['U1_V'] = np.where(D.r_proc_short > 0, 0.0, cV); D['U1_A'] = cA
drop = {'id', 'clean_text', 'date', 'source', 'V_proxy', 'A_proxy', 'V_prior', 'A_prior', 'valence_conf', 'arousal_conf', 'n_chunks', 'nwords'}
feats = [c for c in D.columns if c not in drop]
F = D[feats].astype(float).fillna(D[feats].median(numeric_only=True))
for s in D.source.unique():
    F[f'src_{s}'] = (D.source == s).astype(float)
groups = D.clean_text.factorize()[0]
first_row = pd.Series(np.arange(len(D))).groupby(groups).first().values  # one row per unique text
N = 300
Fs = StandardScaler().fit_transform(F.iloc[first_row])
lenbin = pd.cut(D.nwords, [0, 5, 15, 50, 150, 500]).cat.codes.values


def select(scheme, seed):
    rng = np.random.default_rng(seed)
    if scheme == 'random':
        return rng.choice(first_row, N, replace=False)
    if scheme == 'stratified source x length':
        cells = pd.Series(first_row).groupby([D.source.values[first_row], lenbin[first_row]])
        per = int(np.ceil(N / cells.ngroups))
        pick = np.concatenate([rng.choice(g.values, min(per, len(g)), replace=False) for _, g in cells])
        if len(pick) < N:
            pick = np.concatenate([pick, rng.choice(np.setdiff1d(first_row, pick), N - len(pick), replace=False)])
        return rng.choice(pick, N, replace=False)
    if scheme == 'k-means diversity':
        km = KMeans(N, n_init=1, random_state=seed).fit(Fs)
        d = km.transform(Fs)
        return first_row[np.unique(d.argmin(0))]
    if scheme == 'composite-extremes + random':
        z = (D.U1_V.abs() + D.U1_A.abs()).values[first_row]
        top = first_row[np.argsort(-z)[: N // 2]]
        rest = rng.choice(np.setdiff1d(first_row, top), N - len(top), replace=False)
        return np.concatenate([top, rest])


rows = []
for scheme in ('random', 'stratified source x length', 'k-means diversity', 'composite-extremes + random'):
    for seed in range(6):
        lab = select(scheme, seed)
        tr = np.where(np.isin(groups, groups[lab]))[0]; te = np.where(~np.isin(groups, groups[lab]))[0]
        for k in ('V', 'A'):
            y = D[f'{k}_proxy'].values
            m = make_pipeline(QuantileTransformer(output_distribution='normal', n_quantiles=200), RidgeCV(alphas=np.logspace(-1, 4, 20)))
            m.fit(F.iloc[tr], y[tr])
            rows.append(dict(scheme=scheme, seed=seed, target=k, spearman=spearman(m.predict(F.iloc[te]), y[te])))
R = pd.DataFrame(rows)
print(f'Ridge stacker trained on {N} labelled texts, evaluated on the rest (mean over 6 draws, std in brackets):')
print(R.groupby(['target', 'scheme']).spearman.agg(['mean', 'std']).round(3).to_string())
