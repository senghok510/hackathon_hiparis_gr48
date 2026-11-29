"""Rebuild the two missing feature families from the feature dictionary, fit on pooled TRAIN text_en only.

  tfidf_svd_00..63       word TF-IDF (1-2 grams, max 30,000 terms, min_df=3, max_df=0.98, lowercase,
                         sublinear TF, smoothed IDF, L2) -> TruncatedSVD(64, n_iter=5, random_state=2026)
  char_tfidf_svd_00..63  char TF-IDF (3-5 grams, max 50,000 terms, min_df=4, max_df=0.98, lowercase,
                         unicode accent stripping, sublinear TF, smoothed IDF, L2) -> same SVD settings
text_en = clean_text for English rows, opus-mt-fr-en translation for French rows.
The dictionary does not say whether char n-grams cross word boundaries; ANALYZER below picks one.

Usage: python tfidf_svd.py <text_en.parquet: id, split, text_en> <out.parquet> <model_dir> [--jobs N]
"""
import sys, time, argparse, os
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from scipy import sparse

ANALYZER = 'char_wb'
SPECS = {
    'tfidf_svd': dict(analyzer='word', ngram_range=(1, 2), max_features=30000, min_df=3, max_df=0.98, lowercase=True,
                      sublinear_tf=True, dtype=np.float32),
    'char_tfidf_svd': dict(analyzer=ANALYZER, ngram_range=(3, 5), max_features=50000, min_df=4, max_df=0.98, lowercase=True,
                           strip_accents='unicode', sublinear_tf=True, dtype=np.float32),
}


def par_transform(vec, texts, jobs):
    parts = np.array_split(np.arange(len(texts)), jobs * 4)
    mats = joblib.Parallel(n_jobs=jobs)(joblib.delayed(vec.transform)(texts[p]) for p in parts)
    return sparse.vstack(mats).tocsr()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('model_dir')
    ap.add_argument('--jobs', type=int, default=32); ap.add_argument('--only', default=None)
    a = ap.parse_args(); os.makedirs(a.model_dir, exist_ok=True)
    df = pd.read_parquet(a.src); df['text_en'] = df.text_en.fillna('')
    texts = df.text_en.values; is_tr = (df.split == 'train').values
    cols = {'id': df.id.values}
    for name, spec in SPECS.items():
        if a.only and name != a.only:
            continue
        t = time.time()
        vec = TfidfVectorizer(**spec)
        Xtr = vec.fit_transform(texts[is_tr])
        print(name, 'fit vocab', len(vec.vocabulary_), f'{time.time()-t:.0f}s', flush=True)
        svd = TruncatedSVD(n_components=64, n_iter=5, random_state=2026)
        Ztr = svd.fit_transform(Xtr)
        print(name, 'svd explained', svd.explained_variance_ratio_.sum().round(4), f'{time.time()-t:.0f}s', flush=True)
        Z = np.zeros((len(df), 64), np.float32); Z[is_tr] = Ztr
        Z[~is_tr] = svd.transform(par_transform(vec, texts[~is_tr], a.jobs))
        cols.update({f'{name}_{j:02d}': Z[:, j] for j in range(64)})
        if getattr(vec, 'stop_words_', None) is not None:  # millions of pruned n-grams; not needed to transform
            vec.stop_words_ = None
        joblib.dump((vec, svd), f'{a.model_dir}/{name}.joblib')
        # plain-format copies of the fitted dictionary and projection, readable without sklearn
        terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
        pd.DataFrame({'col': np.arange(len(terms)), 'term': terms, 'idf': vec.idf_.astype(np.float64)}).to_parquet(
            f'{a.model_dir}/{name}_vocab.parquet')
        np.savez_compressed(f'{a.model_dir}/{name}_svd.npz', components=svd.components_.astype(np.float32),
                            explained_variance_ratio=svd.explained_variance_ratio_, singular_values=svd.singular_values_)
        print(name, 'done', f'{time.time()-t:.0f}s', flush=True)
    out = pd.DataFrame(cols)
    out.to_parquet(a.out)
    print('wrote', a.out, out.shape)


if __name__ == '__main__':
    main()
