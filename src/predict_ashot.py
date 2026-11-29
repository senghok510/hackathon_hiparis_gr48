"""Predict valence and arousal with Ashot's expert-only model.

Pipeline, per chunk of raw TEST rows:
    1. build one feature matrix ("view") per feature family: the supplied
       columns, plus word (E) and character (I) TF-IDF + SVD from the text;
    2. score every view with its Ridge expert and z-score each expert;
    3. average the experts of each target;
then calibrate the averaged scores to the working target moments.

Usage:
    python src/predict_ashot.py                 # full TEST set
    python src/predict_ashot.py --nrows 10000   # quick run on 10,000 rows
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import research_next  # noqa: F401  (lets the pickled FrozenView load)
from config import (
    ASHOT_MODEL,
    OUTPUT_DIR,
    SUBMISSION_TEMPLATE,
    TARGET_COLUMNS,
    TARGETS,
    load_json,
    precomputed_families,
    raw_csv,
)
from metrics import calibrate


def load_bundle(path):
    """Load a saved expert bundle (``{'ei': ..., 'models': ...}``)."""
    with warnings.catch_warnings():
        # Old scikit-learn version warnings from the archived pickle.
        warnings.simplefilter('ignore', category=UserWarning)
        return joblib.load(path)


def required_columns(families):
    """Return the raw CSV columns that the model needs."""
    columns = ['id', 'clean_text']
    for family_columns in precomputed_families(families).values():
        columns.extend(family_columns)
    return columns


def build_views(frame, bundle, families):
    """Build the per-family feature matrices for one chunk of rows."""
    text = frame.clean_text.fillna('').astype(str)
    views = {key: frame[cols].to_numpy(float)
             for key, cols in precomputed_families(families).items()}
    for key, (vectorizer, svd) in bundle['ei'].items():
        views[key] = svd.transform(vectorizer.transform(text))
    return views


def predict_chunk(frame, bundle, families):
    """Return raw (uncalibrated) V and A scores, shape (rows, 2)."""
    views = build_views(frame, bundle, families)
    targets = []
    for target in TARGETS:
        expert_scores = [
            (model.predict(view.transform(views[key])) - mean) / sd
            for key, (view, model, mean, sd)
            in bundle['models'][target].items()
        ]
        targets.append(np.mean(expert_scores, axis=0))
    return np.column_stack(targets)


def predict_file(input_path, bundle, families, chunk_size=5000, nrows=None,
                 threads=2):
    """Score a raw CSV chunk by chunk.

    Returns:
        (ids, raw_scores): list of row IDs and an array of shape (rows, 2).
    """
    ids, scores = [], []
    reader = pd.read_csv(input_path, usecols=required_columns(families),
                         chunksize=chunk_size, nrows=nrows)
    with threadpool_limits(limits=threads):
        for chunk in reader:
            ids.extend(chunk.id.tolist())
            scores.append(predict_chunk(chunk, bundle, families))
            print(f'Predicted {len(ids)} rows', flush=True)
    return ids, np.vstack(scores)


def to_submission(ids, raw_scores, full_test):
    """Calibrate scores and return a validated submission data frame.

    Args:
        ids: row IDs in the order of ``raw_scores``.
        raw_scores: array of shape (rows, 2).
        full_test: if True, align rows to the official submission template.
    """
    calibrated = calibrate(raw_scores)
    frame = pd.DataFrame({'id': ids})
    for j, column in enumerate(TARGET_COLUMNS):
        frame[column] = calibrated[:, j]
    if full_test:
        template = pd.read_csv(SUBMISSION_TEMPLATE, usecols=['id'])
        frame = template.merge(frame, how='left', on='id',
                               validate='one_to_one')
        if len(frame) != len(template):
            raise ValueError('Output does not match the template rows')

    values = frame[TARGET_COLUMNS].to_numpy()
    in_range = (values >= 0).all() and (values <= 1).all()
    if not np.isfinite(values).all() or not in_range:
        raise ValueError('Predictions are missing or outside [0, 1]')
    return frame


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--input', type=Path, default=None,
                        help='raw TEST CSV (default: data/raw/x_test_final)')
    parser.add_argument('--output', type=Path, default=None,
                        help='output CSV path')
    parser.add_argument('--model', type=Path, default=ASHOT_MODEL,
                        help='saved expert bundle (.joblib)')
    parser.add_argument('--nrows', type=int, default=None,
                        help='only score the first NROWS rows')
    parser.add_argument('--chunk-size', type=int, default=5000)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    run(args.input, args.output, args.model, args.nrows, args.chunk_size,
        args.threads)


def run(input_path=None, output_path=None, model_path=ASHOT_MODEL,
        nrows=None, chunk_size=5000, threads=2):
    """Predict a raw TEST file and write the submission CSV.

    Returns:
        The path of the written CSV.
    """
    input_path = input_path or raw_csv('test')
    if output_path is None:
        name = ('reproduced_ashot_identity.csv' if nrows is None
                else f'ashot_predictions_{nrows}.csv')
        output_path = OUTPUT_DIR / name
    output_path = Path(output_path)

    families = load_json('feature_families')
    bundle = load_bundle(model_path)
    ids, raw_scores = predict_file(input_path, bundle, families,
                                   chunk_size=chunk_size, nrows=nrows,
                                   threads=threads)
    submission = to_submission(ids, raw_scores, full_test=nrows is None)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, float_format='%.12f')
    np.savez_compressed(output_path.with_suffix('.raw.npz'),
                        ids=ids, scores=raw_scores)
    print('Wrote', output_path)
    return output_path


if __name__ == '__main__':
    main()
