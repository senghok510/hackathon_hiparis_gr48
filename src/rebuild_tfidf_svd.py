"""Rebuild word and character TF-IDF + TruncatedSVD feature families on TRAIN text_en.

Feature families produced:
  - ``tfidf_svd_00..63``: word TF-IDF (1-2 grams, max 30,000 terms, min_df=3,
    max_df=0.98, lowercase, sublinear TF, smoothed IDF, L2) -> TruncatedSVD(64).
  - ``char_tfidf_svd_00..63``: char_wb TF-IDF (3-5 grams, max 50,000 terms,
    min_df=4, max_df=0.98, lowercase, unicode accent stripping, sublinear TF)
    -> TruncatedSVD(64).

Usage:
  python src/rebuild_tfidf_svd.py <text_en.parquet> <out.parquet> <model_dir> [--jobs N]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ANALYZER = "char_wb"
SVD_COMPONENTS = 64
SVD_N_ITER = 5
SVD_RANDOM_STATE = 2026

SPECS = {
    "tfidf_svd": {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "max_features": 30_000,
        "min_df": 3,
        "max_df": 0.98,
        "lowercase": True,
        "sublinear_tf": True,
        "dtype": np.float32,
    },
    "char_tfidf_svd": {
        "analyzer": ANALYZER,
        "ngram_range": (3, 5),
        "max_features": 50_000,
        "min_df": 4,
        "max_df": 0.98,
        "lowercase": True,
        "strip_accents": "unicode",
        "sublinear_tf": True,
        "dtype": np.float32,
    },
}


def parallel_transform(
    vectorizer: TfidfVectorizer, texts: np.ndarray, jobs: int
) -> sparse.csr_matrix:
    """Transform a large text array in parallel chunks using joblib."""
    parts = [p for p in np.array_split(np.arange(len(texts)), max(1, jobs * 4)) if len(p)]
    mats = joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(vectorizer.transform)(texts[part]) for part in parts
    )
    return sparse.vstack(mats).tocsr()


def main() -> None:
    """CLI entry point for fitting and projecting translated TF-IDF + SVD views."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Input text_en Parquet file.")
    parser.add_argument("out", type=Path, help="Output SVD features Parquet file.")
    parser.add_argument("model_dir", type=Path, help="Directory for fitted artifacts.")
    parser.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument(
        "--only",
        choices=list(SPECS),
        default=None,
        help="Optionally fit only one TF-IDF/SVD family.",
    )
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.src)
    df["text_en"] = df["text_en"].fillna("")
    texts = df["text_en"].to_numpy()
    is_train = (df["split"] == "train").to_numpy()

    output_cols: dict[str, np.ndarray] = {"id": df["id"].to_numpy()}
    for name, spec in SPECS.items():
        if args.only and name != args.only:
            continue
        t0 = time.time()
        vectorizer = TfidfVectorizer(**spec)
        x_train = vectorizer.fit_transform(texts[is_train])
        print(
            name,
            "fit vocab",
            len(vectorizer.vocabulary_),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

        svd = TruncatedSVD(
            n_components=SVD_COMPONENTS,
            n_iter=SVD_N_ITER,
            random_state=SVD_RANDOM_STATE,
        )
        z_train = svd.fit_transform(x_train)
        print(
            name,
            "svd explained",
            svd.explained_variance_ratio_.sum().round(4),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

        z_all = np.zeros((len(df), SVD_COMPONENTS), dtype=np.float32)
        z_all[is_train] = z_train
        if (~is_train).any():
            z_all[~is_train] = svd.transform(
                parallel_transform(vectorizer, texts[~is_train], args.jobs)
            )
        for col_idx in range(SVD_COMPONENTS):
            output_cols[f"{name}_{col_idx:02d}"] = z_all[:, col_idx]

        # Drop pruned stop words to avoid serializing millions of unused n-grams.
        if getattr(vectorizer, "stop_words_", None) is not None:
            vectorizer.stop_words_ = None
        joblib.dump((vectorizer, svd), args.model_dir / f"{name}.joblib")

        # Save library-agnostic vocabulary and SVD projection arrays.
        terms = sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get)
        pd.DataFrame(
            {
                "col": np.arange(len(terms)),
                "term": terms,
                "idf": vectorizer.idf_.astype(np.float64),
            }
        ).to_parquet(args.model_dir / f"{name}_vocab.parquet")
        np.savez_compressed(
            args.model_dir / f"{name}_svd.npz",
            components=svd.components_.astype(np.float32),
            explained_variance_ratio=svd.explained_variance_ratio_,
            singular_values=svd.singular_values_,
        )
        print(name, "done", f"{time.time() - t0:.0f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(output_cols)
    out_df.to_parquet(args.out)
    print("wrote", args.out, out_df.shape)


if __name__ == "__main__":
    main()
