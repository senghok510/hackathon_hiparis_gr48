"""Rebuild the two TF-IDF + SVD feature families from the English text.

Both families are fitted on TRAIN rows of ``text_en`` only (see the
feature dictionary):

* ``tfidf_svd_00..63``: word TF-IDF (1-2 grams, max 30,000 terms,
  min_df=3, max_df=0.98, sublinear TF, smoothed IDF, L2) followed by
  TruncatedSVD(64, n_iter=5, random_state=2026);
* ``char_tfidf_svd_00..63``: character TF-IDF (3-5 grams, max 50,000
  terms, min_df=4, max_df=0.98, accent stripping) with the same SVD.

``text_en`` is ``clean_text`` for English rows and the opus-mt-fr-en
translation for French rows. The dictionary does not say whether
character n-grams cross word boundaries; ``CHAR_ANALYZER`` picks one.

Usage:
    python src/rebuild_tfidf_svd.py TEXT_EN.parquet OUT.parquet MODEL_DIR
        [--jobs N] [--only tfidf_svd|char_tfidf_svd]
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

CHAR_ANALYZER = 'char_wb'
SVD_COMPONENTS = 64
SVD_SEED = 2026
SPECS = {
    'tfidf_svd': dict(
        analyzer='word', ngram_range=(1, 2), max_features=30000, min_df=3,
        max_df=0.98, lowercase=True, sublinear_tf=True, dtype=np.float32),
    'char_tfidf_svd': dict(
        analyzer=CHAR_ANALYZER, ngram_range=(3, 5), max_features=50000,
        min_df=4, max_df=0.98, lowercase=True, strip_accents='unicode',
        sublinear_tf=True, dtype=np.float32),
}


def parallel_transform(vectorizer, texts, jobs):
    """Run ``vectorizer.transform`` on ``texts`` in parallel chunks."""
    parts = np.array_split(np.arange(len(texts)), jobs * 4)
    matrices = joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(vectorizer.transform)(texts[part]) for part in parts)
    return sparse.vstack(matrices).tocsr()


def save_plain_copies(name, vectorizer, svd, model_dir):
    """Save the vocabulary/IDF and SVD projection in library-free formats."""
    terms = sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get)
    vocabulary = pd.DataFrame({
        'col': np.arange(len(terms)),
        'term': terms,
        'idf': vectorizer.idf_.astype(np.float64),
    })
    vocabulary.to_parquet(model_dir / f'{name}_vocab.parquet')
    np.savez_compressed(
        model_dir / f'{name}_svd.npz',
        components=svd.components_.astype(np.float32),
        explained_variance_ratio=svd.explained_variance_ratio_,
        singular_values=svd.singular_values_)


def fit_family(name, spec, texts, is_train, model_dir, jobs):
    """Fit one family on TRAIN text and return its features for all rows."""
    start = time.time()
    vectorizer = TfidfVectorizer(**spec)
    train_matrix = vectorizer.fit_transform(texts[is_train])
    print(name, 'fit vocab', len(vectorizer.vocabulary_),
          f'{time.time() - start:.0f}s', flush=True)

    svd = TruncatedSVD(n_components=SVD_COMPONENTS, n_iter=5,
                       random_state=SVD_SEED)
    train_features = svd.fit_transform(train_matrix)
    explained = svd.explained_variance_ratio_.sum().round(4)
    print(name, 'svd explained', explained,
          f'{time.time() - start:.0f}s', flush=True)

    features = np.zeros((len(texts), SVD_COMPONENTS), np.float32)
    features[is_train] = train_features
    features[~is_train] = svd.transform(
        parallel_transform(vectorizer, texts[~is_train], jobs))

    # The pruned n-gram list can hold millions of entries and is not
    # needed to transform new text, so drop it before saving.
    if getattr(vectorizer, 'stop_words_', None) is not None:
        vectorizer.stop_words_ = None
    joblib.dump((vectorizer, svd), model_dir / f'{name}.joblib')
    save_plain_copies(name, vectorizer, svd, model_dir)
    print(name, 'done', f'{time.time() - start:.0f}s', flush=True)
    return {f'{name}_{j:02d}': features[:, j] for j in range(SVD_COMPONENTS)}


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('src', type=Path,
                        help='parquet with id, split, text_en')
    parser.add_argument('out', type=Path, help='output features parquet')
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=32)
    parser.add_argument('--only', choices=list(SPECS), default=None)
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    text = pd.read_parquet(args.src)
    texts = text.text_en.fillna('').values
    is_train = (text.split == 'train').values
    columns = {'id': text.id.values}
    for name, spec in SPECS.items():
        if args.only and name != args.only:
            continue
        columns.update(fit_family(name, spec, texts, is_train,
                                  args.model_dir, args.jobs))

    features = pd.DataFrame(columns)
    features.to_parquet(args.out)
    print('wrote', args.out, features.shape)


if __name__ == '__main__':
    main()
