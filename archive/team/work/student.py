"""S3/S6 students: TF-IDF (hashed word 1-2 grams) linear models trained on label-free pseudo-labels.

  S3: ridge on the unit-weighted composites U1_V / U1_A (weak-supervision distillation).
  S6: logistic regression predicting whether the speech contains '!' from its words alone
      (punctuation is invisible to the tokenizer), as a distant-supervision arousal signal.
Texts identical to validation texts are excluded from training.
Usage: python student.py <val_parquet> <out_parquet>
"""
import sys, time
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge, LogisticRegression

TRAIN = '/home/nucrow/W/HiParis/Hickathon/Hi!ckathon-Challenge/x_train_final.csv'
CACHE = '/home/nucrow/W/HiParis/Hickathon/work/cache'


def text_with_source(df):
    return ('__src_' + df.source + ' ' + df.clean_text.fillna('')).values


def main(val_path, out_path):
    t0 = time.time()
    tr = pd.read_csv(TRAIN, usecols=['id', 'clean_text', 'source'], engine='pyarrow')
    feats = pd.read_parquet(f'{CACHE}/train_feats.parquet', columns=['id', 'U1_V', 'U1_A'])
    tr = tr.merge(feats, on='id')
    val = pd.read_parquet(val_path, columns=['id', 'clean_text', 'source'])
    tr = tr[~tr.clean_text.isin(set(val.clean_text))].reset_index(drop=True)
    excl = tr.clean_text.fillna('').str.contains('!').astype(int).values
    print('train rows', len(tr), f'{time.time()-t0:.0f}s', flush=True)

    hv = HashingVectorizer(n_features=2 ** 21, ngram_range=(1, 2), alternate_sign=False, norm=None, lowercase=True)
    tfidf = TfidfTransformer(sublinear_tf=True)
    Xtr = tfidf.fit_transform(hv.transform(text_with_source(tr))).astype(np.float32)
    Xva = tfidf.transform(hv.transform(text_with_source(val))).astype(np.float32)
    print('tfidf done', Xtr.shape, f'{time.time()-t0:.0f}s', flush=True)

    rng = np.random.default_rng(0); hold = rng.random(len(tr)) < 0.02
    out = pd.DataFrame(index=val.index)
    for k in ('V', 'A'):
        y = tr[f'U1_{k}'].values
        # alpha=0.3 chosen from a first run (held-out pseudo-label fidelity r=0.903 for V); fit once to save time
        m = Ridge(alpha=0.3, solver='sparse_cg', max_iter=200, tol=1e-4).fit(Xtr[~hold], y[~hold])
        print(f'  student {k}: held-out fidelity r={np.corrcoef(m.predict(Xtr[hold]), y[hold])[0, 1]:.3f}', flush=True)
        out[f'stu_{k}'] = m.predict(Xva)
        joblib.dump(m, f'{CACHE}/student_{k}.joblib')
    lr = LogisticRegression(C=4.0, max_iter=300, solver='saga' if False else 'lbfgs')
    lr.fit(Xtr, excl)
    out['s6_excl'] = lr.predict_proba(Xva)[:, 1]
    joblib.dump(lr, f'{CACHE}/student_excl.joblib'); joblib.dump((hv, tfidf), f'{CACHE}/tfidf.joblib')
    out.to_parquet(out_path)
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
