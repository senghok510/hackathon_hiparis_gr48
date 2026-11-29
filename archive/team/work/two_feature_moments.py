"""Two-feature predictions mapped onto the known hidden-test moments (V 0.485/0.081, A 0.518/0.079).

Per target: rank-normalise the two columns (QuantileTransformer fit on the 15k proxy-labelled train rows), fit
OLS weights on those rows, reshape the OLS output with an isotonic regression learnt on the same rows, then map
the predictions for ALL 372,812 test ids affinely onto the known mean and sd (moments computed over the full
test set). Scores the result on the 3,728 rescaled mock proxy test rows and writes a local CSV in the
y_test_zero.csv format. It never submits anything.
NOTE: the weights and the isotonic shape come from proxy labels.

Usage: python two_feature_moments.py <out.csv> [--vpair all|provided]
"""
import sys, os, argparse
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W); sys.path.insert(0, f'{W}/validation/scripts')
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from ccc_eval import ccc
from two_feature_submission import student_V

DATA = f'{W}/../Hi!ckathon-Challenge'
MOM = {'V': (0.485, 0.081), 'A': (0.518, 0.079)}
PAIRS = {'A': ['native_exclamation_sentence_fraction', 'tfidf_svd_02'],
         'V_all': ['r_proc_density', 'stu_V'],
         'V_provided': ['nrc_V_mean', 'native_negations_density']}
TCOL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}


class Pair:
    def fit(self, X, y):
        self.qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, subsample=10**9).fit(X)
        Z = np.c_[np.ones(len(X)), self.qt.transform(X)]
        self.beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        self.iso = IsotonicRegression(out_of_bounds='clip').fit(Z @ self.beta, y)
        return self

    def raw(self, X):
        return np.c_[np.ones(len(X)), self.qt.transform(X)] @ self.beta

    def shaped(self, X):
        return self.iso.predict(self.raw(X))


def to_moments(p, k, ref=None):
    ref = p if ref is None else ref
    m, s = MOM[k]
    return m + s * (p - ref.mean()) / ref.std()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--vpair', default='all'); a = ap.parse_args()
    cols = {'V': PAIRS[f'V_{a.vpair}'], 'A': PAIRS['A']}
    L = pd.concat([pd.read_parquet(f'{W}/validation/val10k_feats.parquet'), pd.read_parquet(f'{W}/validation/val5k_feats.parquet')])
    L = L.drop_duplicates('id').merge(pd.read_parquet(f'{W}/validation/val_tfidf_svd.parquet'), on='id', how='left')
    models = {k: Pair().fit(L[cols[k]].values, L[f'{k}_proxy'].values) for k in ('V', 'A')}

    tmpl = pd.read_csv(f'{DATA}/y_test_zero.csv', usecols=['id'])
    need = sorted({c for k in cols for c in cols[k]} - {'tfidf_svd_02', 'stu_V', 'r_proc_density'})
    X = pd.read_csv(f'{DATA}/x_test_final.csv', usecols=['id', 'source', 'clean_text'] + need, engine='pyarrow')
    X = X.merge(pd.read_parquet(f'{W}/cache/tfidf_svd/svd_word.parquet', columns=['id', 'tfidf_svd_02']), on='id', how='left')
    if 'r_proc_density' in cols['V']:
        X = X.merge(pd.read_parquet(f'{W}/cache/test_feats.parquet', columns=['id', 'r_proc_density']), on='id', how='left')
    if 'stu_V' in cols['V']:
        X['stu_V'] = student_V(X)
    X = tmpl.merge(X, on='id', how='left')
    assert len(X) == len(tmpl) and X[cols['V'] + cols['A']].notna().all().all()

    mock = pd.read_csv(f'{W}/validation/y_test_1pct_mock_rescaled.csv')
    # the full-test features must agree with the ones the search used on the mock rows
    MF = pd.read_parquet(f'{W}/validation/mock3728_feats.parquet').merge(
        pd.read_parquet(f'{W}/validation/mock3728_tfidf_svd.parquet'), on='id')
    chk = MF[['id'] + cols['V'] + cols['A']].merge(X[['id'] + cols['V'] + cols['A']], on='id', suffixes=('_m', ''))
    for c in cols['V'] + cols['A']:
        assert np.allclose(chk[c + '_m'], chk[c], atol=1e-5), c

    out = pd.DataFrame({'id': X.id})
    in_mock = X.id.isin(mock.id).values
    for k in ('V', 'A'):
        m = models[k]; Xk = X[cols[k]].values
        lin, shp = m.raw(Xk), m.shaped(Xk)
        p = np.clip(to_moments(shp, k), 0, 1)
        out[TCOL[k]] = p
        t = mock.set_index('id').loc[X.id[in_mock], TCOL[k]].values
        print(f'{k} {cols[k]} weights {np.round(m.beta[1:], 4)}')
        print(f'   mock CCC: linear {ccc(to_moments(lin, k)[in_mock], t):.3f} | isotonic {ccc(p[in_mock], t):.3f}'
              f' (moments from the full test set) | isotonic, moments from the mock rows {ccc(to_moments(shp[in_mock], k), t):.3f}')
        print(f'   output mean {p.mean():.4f} sd {p.std():.4f} range [{p.min():.3f}, {p.max():.3f}];'
              f' mock-row mean {p[in_mock].mean():.4f} sd {p[in_mock].std():.4f}')
    out.to_csv(a.out, index=False)
    print('wrote', a.out, out.shape)


if __name__ == '__main__':
    main()
