"""Train Ashot's expert-only model from raw TRAIN rows (no target labels).

Weak supervision: for each target (V, A) and each feature family, a
"teacher" score is built from hand-picked linguistic anchor columns
(``configs/ashot_anchors.json``). Each family's Ridge "expert" then learns
the average teacher of the *other* families, so no family learns from its
own anchors.

Steps:
    1. sample rows from TRAIN and split them into fit/reference groups by a
       hash of the normalised text (duplicates never cross the split);
    2. build one feature view per family, including word (E) and character
       (I) TF-IDF + SVD fitted on the text;
    3. build anchor teachers and fit one Ridge expert per family/target.

Usage:
    python src/train_ashot.py                 # historical 60k-row sample
    python src/train_ashot.py --nrows 10000   # quick run on 10,000 rows
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from config import (
    OUTPUT_DIR,
    TARGETS,
    TRAIN_ROWS,
    load_json,
    precomputed_families,
    raw_csv,
)
from research_next import FrozenView

SEED = 42
RIDGE_ALPHA = 10
SVD_COMPONENTS = 64

# TF-IDF settings of the two text families.
TEXT_VECTORIZERS = {
    'E': dict(analyzer='word', ngram_range=(1, 2), max_features=30000),
    'I': dict(analyzer='char', ngram_range=(3, 5), max_features=50000),
}

# Per target: (rank transform, families with an expert, description).
EXPERT_SPECS = {
    'V': ('midrank_normal', 'ABDEFGHI', 'experts_controle_midrank_normal'),
    'A': ('midrank_uniforme', 'ADEFGHI', 'students_complet_sans_B'),
}


def zscore(x):
    """Column-wise z-scores; constant columns are left centred only."""
    x = np.asarray(x, float)
    spread = x.std(0)
    return (x - x.mean(0)) / np.where(spread > 1e-10, spread, 1.0)


def normalise_text(text):
    """Lower-case and collapse whitespace, used to group duplicate texts."""
    return re.sub(r'\s+', ' ', text.casefold()).strip()


def sample_train(path, sample_n, nrows=None, chunk_size=10000):
    """Randomly sample about ``sample_n`` rows of the TRAIN CSV.

    With ``nrows`` only the first ``nrows`` rows are read, and the sampling
    fraction is computed relative to ``nrows`` instead of the full TRAIN.
    """
    total = TRAIN_ROWS if nrows is None else nrows
    fraction = min(1, sample_n / total)
    rng = np.random.default_rng(SEED)
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunk_size, nrows=nrows):
        kept = chunk[rng.random(len(chunk)) < fraction]
        if len(kept):
            parts.append(kept)
    return pd.concat(parts, ignore_index=True)


def split_fit_reference(text):
    """Return a boolean mask: True for the ~80% "fit" rows.

    Rows are assigned by a hash of the normalised text, so identical texts
    always land on the same side.
    """
    groups = text.map(normalise_text)
    hashes = pd.util.hash_pandas_object(groups, index=False)
    fit = hashes.to_numpy(np.uint64) % 5 != 0
    assert not set(groups[fit]) & set(groups[~fit])
    return fit


def fit_text_views(text):
    """Fit the E/I TF-IDF + SVD pipelines on ``text``.

    Returns:
        (views, pipelines): SVD features per family and the fitted
        ``(vectorizer, svd)`` pair per family.
    """
    views, pipelines = {}, {}
    for key, params in TEXT_VECTORIZERS.items():
        vectorizer = TfidfVectorizer(**params, min_df=2, sublinear_tf=True,
                                     dtype=np.float32)
        matrix = vectorizer.fit_transform(text)
        svd = TruncatedSVD(SVD_COMPONENTS, n_iter=5, random_state=SEED)
        svd.fit(matrix)
        views[key] = svd.transform(matrix)
        pipelines[key] = (vectorizer, svd)
        print('Fitted native SVD', key, flush=True)
    return views, pipelines


def anchor_teachers(rows, anchors):
    """Build one weak teacher score per target and anchor family.

    Each anchor column is rank-transformed, signed (+1 / -1), averaged
    within its family and z-scored.
    """
    teachers = {}
    for target in TARGETS:
        teachers[target] = {}
        for family, terms in anchors[target].items():
            signals = []
            for column, sign in terms:
                values = rows[[column]].to_numpy(float)
                view = FrozenView().fit(values, 'midrank_normal')
                signals.append(sign * view.transform(values).mean(1))
            score = zscore(np.mean(signals, axis=0))
            if family == 'B':
                # The NRC lexicon signal is meaningless without lexicon hits.
                score[rows['nrc_hit_count_log'].to_numpy() == 0] = 0
            teachers[target][family] = score
    return teachers


def fit_experts(views, teachers):
    """Fit one Ridge expert per target and family (leave-family-out).

    Returns:
        ``{target: {family: (view, ridge, score_mean, score_sd)}}``.
    """
    models = {}
    for target, (mode, families, _) in EXPERT_SPECS.items():
        models[target] = {}
        for family in families:
            others = [score for name, score in teachers[target].items()
                      if name != family]
            teacher = zscore(np.mean(others, axis=0))
            view = FrozenView().fit(views[family], mode)
            features = view.transform(views[family])
            model = Ridge(alpha=RIDGE_ALPHA).fit(features, teacher)
            score = model.predict(features)
            models[target][family] = (view, model, float(score.mean()),
                                      float(score.std()))
        print('Fitted experts', target, list(models[target]), flush=True)
    return models


def train(input_path=None, output_path=None, sample_n=60000, nrows=None,
          threads=2):
    """Train the expert bundle and save it with a small JSON report.

    Returns:
        The path of the saved ``.joblib`` bundle.
    """
    input_path = input_path or raw_csv('train')
    output_path = Path(output_path or OUTPUT_DIR / 'refit_ashot'
                       / 'models_08.joblib')
    families = load_json('feature_families')
    anchors = load_json('ashot_anchors')

    sample = sample_train(input_path, sample_n, nrows=nrows)
    text = sample.clean_text.fillna('').astype(str)
    fit = split_fit_reference(text)
    if sample_n == 60000 and nrows is None:
        # Sizes of the historical sample, as a reproducibility check.
        assert len(sample) == 59644 and fit.sum() == 45984
    print('Sample / fit / ref', len(sample), int(fit.sum()),
          int((~fit).sum()), flush=True)

    fit_rows = sample.loc[fit]
    views = {key: fit_rows[cols].to_numpy(float)
             for key, cols in precomputed_families(families).items()}
    with threadpool_limits(limits=threads):
        text_views, pipelines = fit_text_views(text[fit])
        views.update(text_views)
        teachers = anchor_teachers(fit_rows, anchors)
        models = fit_experts(views, teachers)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(ei=pipelines, models=models, specs=EXPERT_SPECS),
                output_path)
    report = dict(
        sample_rows=len(sample), fit_rows=int(fit.sum()),
        ref_rows=int((~fit).sum()), seed=SEED,
        supervision='feature-based linguistic anchors only',
        status='reconstructed training implementation; original inference '
               'bundle remains the historical reference')
    output_path.with_suffix('.fit.json').write_text(
        json.dumps(report, indent=2))
    print('Saved', output_path)
    return output_path


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--input', type=Path, default=None,
                        help='raw TRAIN CSV (default: data/raw/x_train_final)')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--sample-n', type=int, default=60000,
                        help='approximate number of rows to sample')
    parser.add_argument('--nrows', type=int, default=None,
                        help='only read the first NROWS rows of TRAIN')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    train(args.input, args.output, args.sample_n, args.nrows, args.threads)


if __name__ == '__main__':
    main()
