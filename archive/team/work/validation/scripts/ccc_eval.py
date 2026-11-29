"""Re-score all strategies with Lin's concordance correlation coefficient (CCC) against proxy labels.

CCC = 2 cov(x, y) / (var x + var y + (mean x - mean y)^2), so it punishes a wrong mean and a wrong
spread as well as a wrong ranking. For each strategy we report:
  spearman, pearson                 ranking quality (pearson = best CCC reachable by an affine map)
  ccc_raw                           the strategy's own numbers, untouched (only meaningful for 0..1 features)
  ccc_eb1                           blind: ranks mapped onto EmoBank sentence distribution, full spread
  ccc_pipe                          blind: what predict.py does (EmoBank, shrunk 0.6 V / 0.7 A)
  ccc_proxyq                          oracle: ranks mapped onto the proxy label distribution itself
Usage: python ccc_eval.py <feats.parquet> [<feats2.parquet> ...]   (frames are scored separately and pooled)
"""
import sys, os, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd
from composites import composite, robust_z, first_pc, VAL_SIGNS, ARO_SIGNS
warnings.filterwarnings('ignore')

EB = pd.read_csv('/home/nucrow/W/HiParis/Hickathon/work/ext/emobank.csv')
PRIOR = {'V': np.sort((EB.V.values - 1) / 4), 'A': np.sort((EB.A.values - 1) / 4)}
SHRINK = {'V': 0.6, 'A': 0.7}


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
    vx, vy = x.var(), y.var()
    return 2 * np.mean((x - x.mean()) * (y - y.mean())) / (vx + vy + (x.mean() - y.mean()) ** 2)


def qmap(pred, dist, shrink=1.0):
    q = (pd.Series(pred).rank(method='average').values - 0.5) / len(pred)
    x = np.quantile(np.sort(dist), q)
    return dist.mean() + shrink * (x - dist.mean())


def strategies(D):
    """Return {name: (V, A)} of raw strategy outputs (label-free)."""
    D = D.copy()
    cV, ZV = composite(D, VAL_SIGNS); cA, ZA = composite(D, ARO_SIGNS)
    D['U1_V'] = np.where(D.r_proc_short > 0, 0.0, cV); D['U1_A'] = cA
    pV, _ = first_pc(ZV, 'nrc_V_mean'); pA, _ = first_pc(ZA, 'nrc_A_mean')
    zV = [robust_z(D.U1_V), robust_z(D.w2v_V.fillna(D.w2v_V.median())), robust_z(D.stu_V)]
    zA = [robust_z(D.U1_A), robust_z(D.stu_A), robust_z(D.s6_excl)]
    eV = np.where(D.r_proc_short > 0, 0.0, np.mean(zV, axis=0)); eA = np.mean(zA, axis=0)
    eA = np.where((D.r_proc_short > 0) | (D.r_verdict > 0), np.quantile(eA, 0.10), eA)
    return D, {
        'S1  given NRC word means': (D.nrc_V_mean.values, D.nrc_A_mean.values),
        'S1b native NRC v2.1 lexicon': (D.lx_v_neg.fillna(0).values, D.lx_a_polar.fillna(0).values),
        'S2  GloVe-50 lexicon projection': (D.g50_V.values, D.g50_A.values),
        'S2b in-domain word2vec lexicon': (D.w2v_V.fillna(D.w2v_V.median()).values, D.w2v_A.fillna(D.w2v_A.median()).values),
        'S3  TF-IDF student (U1 pseudo-labels)': (D.stu_V.values, D.stu_A.values),
        'S5  first principal component': (pV.values, pA.values),
        'S6  "!"-predictor': (None, D.s6_excl.values),
        'U1  unit-weighted composite + rules': (D.U1_V.values, D.U1_A.values),
        'E2  label-free ensemble (predict.py)': (eV, eA),
    }


def score_all(D, C):
    rows = []
    for name, (pv, pa) in C.items():
        for k, p in (('V', pv), ('A', pa)):
            if p is None:
                continue
            y = D[f'{k}_proxy'].values
            p = np.asarray(p, float)
            rows.append(dict(strategy=name, target=k, spearman=pd.Series(p).corr(pd.Series(y), method='spearman'),
                             pearson=np.corrcoef(p, y)[0, 1], ccc_raw=ccc(p, y),
                             ccc_eb1=ccc(qmap(p, PRIOR[k]), y), ccc_pipe=ccc(qmap(p, PRIOR[k], SHRINK[k]), y),
                             ccc_proxyq=ccc(qmap(p, y), y)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    frames = [pd.read_parquet(p) for p in sys.argv[1:]]
    for D in frames:
        D, C = strategies(D)
        R = score_all(D, C)
        print(f'\n=== {D.set.iloc[0]} (n={len(D)}) ===')
        for k in ('V', 'A'):
            print(R[R.target == k].drop(columns='target').round(3).to_string(index=False))
        by = []
        for s, g in D.groupby('source'):
            g = g.reset_index(drop=True); _, Cg = strategies(g)  # z-scores recomputed within source = per-source ranking quality
            for k, i in (('V', 0), ('A', 1)):
                p = C['E2  label-free ensemble (predict.py)'][i][D.source.values == s]
                by.append(dict(source=s, target=k, spearman=pd.Series(p).corr(g[f'{k}_proxy'], method='spearman'),
                               ccc_pipe=ccc(qmap(C['E2  label-free ensemble (predict.py)'][i], PRIOR[k], SHRINK[k])[D.source.values == s], g[f'{k}_proxy']),
                               proxy_mean=g[f'{k}_proxy'].mean(), proxy_sd=g[f'{k}_proxy'].std()))
        print('E2 by source:\n' + pd.DataFrame(by).round(3).to_string(index=False))
        for k in ('V', 'A'):
            y = D[f'{k}_proxy']
            print(f'{k}: proxy mean {y.mean():.3f} sd {y.std():.3f} | EmoBank mean {PRIOR[k].mean():.3f} sd {PRIOR[k].std():.3f}')
