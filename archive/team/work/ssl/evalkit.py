"""Shared scoring for the work/ssl experiments.

KNOWN-MOMENT PROTOCOL (2026-11-29, replaces the old one below): the hidden test moments are known
(V mean 0.485 / SD 0.081, A 0.518 / 0.079). Every prediction is mapped affinely onto them (its own mean/SD over the
rows being scored) and scored with Lin's CCC against y_test_1pct_mock_rescaled.csv (mock affinely rescaled to
the same moments). With matched moments CCC == Pearson r, so only the ranking *and the shape* of a prediction matter.
`ccc` columns = linear (affine) output; `shape` columns = prediction ranks mapped onto the quantiles of the training
labels first (then onto the known moments).

Old protocol (kept for reference, no longer used for scoring):
  * draw n labelled rows from the 15k proxy TRAIN pool (same seeds for every method),
  * fit RidgeCV (GCV over alphas) on those n rows; features are quantile-normalised (fitted on pool rows, no labels),
  * predict the 3,728 mock TEST rows, z-score the predictions and map them to the n labelled rows' mean/SD
    (CCC punishes the shrinkage ridge produces), score Lin's CCC against proxy.
Label-free scores are scored the same way (sign fixed a priori, mean/SD from the n labels) plus Spearman.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import QuantileTransformer, StandardScaler

D = '/home/nucrow/W/HiParis/Hickathon/work/ssl/data'
NS = (100, 200, 400, 1000)
DRAWS = 10
ALPHAS = np.logspace(-2, 5, 29)


def ccc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return 2 * np.cov(p, y, bias=True)[0, 1] / (p.var() + y.var() + (p.mean() - y.mean()) ** 2)


TARGET = {'V': (0.485, 0.081), 'A': (0.518, 0.079)}
RESCALED = '/home/nucrow/W/HiParis/Hickathon/work/validation/y_test_1pct_mock_rescaled.csv'


def load():
    df = pd.read_parquet(f'{D}/eval_rows.parquet')
    r = pd.read_csv(RESCALED).rename(columns={'valence_chunks_weighted_mean': 'Vr', 'arousal_chunks_weighted_mean': 'Ar'})
    df = df.merge(r, on='id', how='left')
    assert df.Vr[df.part == 'test'].notna().all()
    return df


def known(pred, t):
    """Affine map onto the known hidden-test moments of target t."""
    p = np.asarray(pred, float)
    m, s = TARGET[t]
    return m + s * (p - p.mean()) / (p.std(ddof=1) + 1e-12)


def shaped(pred, ylab, t):
    """Rank-map pred onto the empirical quantiles of ylab (the label distribution's shape), then onto known moments."""
    p = np.asarray(pred, float)
    q = (rankdata(p) - 0.5) / len(p)
    return known(np.quantile(np.asarray(ylab, float), q), t)


def ccck(pred, df, t):
    """Known-moment CCC of a prediction over the mock test rows (pred aligned to df.part == 'test')."""
    te = df.part.values == 'test'
    return ccc(known(pred, t), df[t + 'r'].values[te])


def draws(df, n, k=DRAWS):
    pool = np.flatnonzero(df.part.values == 'pool')
    return [np.random.default_rng(1000 * n + s).choice(pool, n, replace=False) for s in range(k)]


def match(pred, ylab):
    z = (pred - pred.mean()) / (pred.std() + 1e-12)
    return ylab.mean() + ylab.std() * z


def prep(X, df, quantile=True):
    X = np.asarray(X, np.float64)
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X[df.part.values == 'pool'], axis=0)
    X = np.where(np.isnan(X), med, X)
    pool = df.part.values == 'pool'
    if quantile:
        qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=10**6, random_state=0)
        qt.fit(X[pool]); X = qt.transform(X)
    sc = StandardScaler().fit(X[pool]); X = sc.transform(X)
    return np.nan_to_num(X)


def probe(X, df, ns=NS, k=DRAWS, quantile=True, model=None):
    """Return {(target, n): (mean known-moment CCC, sd, mean pearson, mean shaped CCC)} on the mock test rows."""
    X = prep(X, df, quantile)
    te = np.flatnonzero(df.part.values == 'test')
    out = {}
    for t in ('V', 'A'):
        y = df[t].values
        for n in ns:
            yr = df[t + 'r'].values[te]
            cs, rs, ss = [], [], []
            for idx in draws(df, n, k):
                m = model() if model else RidgeCV(alphas=ALPHAS)
                m.fit(X[idx], y[idx])
                p = m.predict(X[te])
                cs.append(ccc(known(p, t), yr)); rs.append(np.corrcoef(p, y[te])[0, 1])
                ss.append(ccc(shaped(p, y[idx], t), yr))
            out[(t, n)] = (np.mean(cs), np.std(cs), np.mean(rs), np.mean(ss))
    return out


def zeroshot(score, df, target, ns=NS, k=DRAWS):
    """Label-free score (higher = more of the target). Spearman on test; CCC with mean/SD from n labels; oracle."""
    te = df.part.values == 'test'
    s = np.asarray(score, float)
    s = np.where(np.isfinite(s), s, np.nanmedian(s))
    y = df[target].values
    yr = df[target + 'r'].values[te]
    res = {'spearman': spearmanr(s[te], y[te])[0], 'pearson': np.corrcoef(s[te], y[te])[0, 1]}
    zs = (rankdata(s[te]) - 0.5) / te.sum()
    from scipy.special import ndtri
    res['ccc'] = ccc(known(s[te], target), yr)                  # linear output at the known moments
    res['ccc_gauss'] = ccc(known(ndtri(zs), target), yr)        # Gaussian shape at the known moments
    res['ccc_oracle'] = ccc(known(np.quantile(yr, zs), target), yr)   # mock's own shape (upper bound for shaping)
    for n in ns:   # shape from the quantiles of n proxy pool labels
        res[f'ccc_shape_n{n}'] = np.mean([ccc(shaped(s[te], y[i], target), yr) for i in draws(df, n, k)])
        res[f'ccc_n{n}'] = res['ccc']      # backwards-compatible key: known-moment CCC no longer depends on n
    return res


def fmt_probe(name, out, ns=NS):
    v = ' '.join(f'{out[("V", n)][0]:.3f}' for n in ns)
    a = ' '.join(f'{out[("A", n)][0]:.3f}' for n in ns)
    vs = ' '.join(f'{out[("V", n)][3]:.3f}' for n in ns)
    as_ = ' '.join(f'{out[("A", n)][3]:.3f}' for n in ns)
    return f'{name:46s} V[{v}]  A[{a}]   shaped V[{vs}] A[{as_}]'


def by_source_probe(X, df, n=400, k=DRAWS, quantile=True):
    X = prep(X, df, quantile)
    te = np.flatnonzero(df.part.values == 'test')
    src = df.source.values[te]
    res = {}
    for t in ('V', 'A'):
        y = df[t].values
        yr = df[t + 'r'].values[te]
        P = []
        for idx in draws(df, n, k):
            m = RidgeCV(alphas=ALPHAS).fit(X[idx], y[idx])
            P.append(known(m.predict(X[te]), t))
        P = np.mean(P, axis=0)
        res[t] = {s: ccc(P[src == s], yr[src == s]) for s in np.unique(src)}
    return res
