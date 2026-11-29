"""Two-feature submission: each target predicted from two columns.

  arousal: native_exclamation_sentence_fraction (+) and tfidf_svd_02 (-)
  valence: one of the candidate pairs below (chosen with --vpair)

Each column is rank-normalised (QuantileTransformer fit on the labelled rows), the two weights are fit by OLS
on the proxy-labelled training rows (validation 10k + 5k), and predictions are rescaled to the labels' mean/SD,
which is what CCC rewards. NOTE: the weights and the scale come from proxy labels (an external API teacher).
Writes a local CSV in the y_test_zero.csv format; it never submits anything.

Usage: python two_feature_submission.py <out.csv> [--vpair provided|student] [--eval-only]
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validation', 'scripts'))
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import QuantileTransformer
from ccc_eval import ccc

W = os.path.dirname(os.path.abspath(__file__))
DATA = f'{W}/../Hi!ckathon-Challenge'
PAIRS = {'A': ['native_exclamation_sentence_fraction', 'tfidf_svd_02'],
         'V_provided': ['nrc_V_q10', 'native_negations_density'],
         'V_student': ['stu_V', 'native_titlecase_word_fraction']}


def student_V(df):
    hv, tfidf = joblib.load(f'{W}/cache/tfidf.joblib')
    X = tfidf.transform(hv.transform(('__src_' + df.source + ' ' + df.clean_text.fillna('')).values))
    return joblib.load(f'{W}/cache/student_V.joblib').predict(X)


class TwoFeature:
    def fit(self, X, y):
        self.qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, subsample=10**9).fit(X)
        Z = np.c_[np.ones(len(X)), self.qt.transform(X)]
        self.beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        p = Z @ self.beta
        self.p_mu, self.p_sd, self.y_mu, self.y_sd = p.mean(), p.std(), y.mean(), y.std()
        return self

    def predict(self, X):
        p = np.c_[np.ones(len(X)), self.qt.transform(X)] @ self.beta
        return np.clip(self.y_mu + self.y_sd * (p - self.p_mu) / self.p_sd, 0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--vpair', default='student')
    ap.add_argument('--eval-only', action='store_true'); a = ap.parse_args()
    tf = pd.read_parquet(f'{W}/validation/val_tfidf_svd.parquet', columns=['id', 'tfidf_svd_02'])
    L = pd.concat([pd.read_parquet(f'{W}/validation/val10k_feats.parquet').assign(part='10k'),
                   pd.read_parquet(f'{W}/validation/val5k_feats.parquet').assign(part='5k')])
    L = L.drop_duplicates('id').merge(tf, on='id', how='left')
    cols = {'V': PAIRS[f'V_{a.vpair}'], 'A': PAIRS['A']}

    # held-out checks: fit on 10k, score on 5k; then fit on all labelled rows, score on the mock test labels
    for k in ('V', 'A'):
        tr, te = L[L.part == '10k'], L[L.part == '5k']
        m = TwoFeature().fit(tr[cols[k]].values, tr[f'{k}_proxy'].values)
        print(f'{k} {cols[k]} weights {np.round(m.beta[1:], 4)} | fit 10k -> 5k CCC {ccc(m.predict(te[cols[k]].values), te[f"{k}_proxy"]):.3f}')
    models = {k: TwoFeature().fit(L[cols[k]].values, L[f'{k}_proxy'].values) for k in ('V', 'A')}

    tmpl = pd.read_csv(f'{DATA}/y_test_zero.csv', usecols=['id'])
    need = sorted({c for k in cols for c in cols[k] if c not in ('tfidf_svd_02', 'stu_V')})
    X = pd.read_csv(f'{DATA}/x_test_final.csv', usecols=['id', 'source', 'clean_text'] + need, engine='pyarrow')
    X = X.merge(pd.read_parquet(f'{W}/cache/tfidf_svd/svd_word.parquet', columns=['id', 'tfidf_svd_02']), on='id', how='left')
    if 'stu_V' in cols['V']:
        X['stu_V'] = student_V(X)
    X = tmpl.merge(X, on='id', how='left')
    assert X[cols['V'] + cols['A']].notna().all().all() and len(X) == len(tmpl)
    out = pd.DataFrame({'id': X.id, 'valence_chunks_weighted_mean': models['V'].predict(X[cols['V']].values),
                        'arousal_chunks_weighted_mean': models['A'].predict(X[cols['A']].values)})
    mock = pd.read_csv(f'{W}/validation/y_test_1pct_mock.csv').merge(out, on='id', suffixes=('_proxy', ''))
    print(f'mock proxy test rows (n={len(mock)}): CCC V {ccc(mock.valence_chunks_weighted_mean, mock.valence_chunks_weighted_mean_proxy):.3f}'
          f' A {ccc(mock.arousal_chunks_weighted_mean, mock.arousal_chunks_weighted_mean_proxy):.3f}')
    if not a.eval_only:
        out.to_csv(a.out, index=False)
        print('wrote', a.out, out.shape, out.describe().loc[['mean', 'std', 'min', 'max']].round(3).to_dict())


if __name__ == '__main__':
    main()
