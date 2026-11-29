"""Calibration and evaluation helpers (no model fitting).

The competition score is the concordance correlation coefficient (CCC).
Because CCC penalises location and scale errors, every prediction vector is
mapped to the prescribed working moments before it is written or scored.

Usage:
    python src/metrics.py PREDICTIONS.csv [--labels LABELS.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import MOMENTS, ROOT, TARGET_COLUMNS

# Kept for backward compatibility with scripts importing these names.
COLS = TARGET_COLUMNS
DEFAULT_LABELS = (ROOT / 'data' / 'evaluation'
                  / 'y_test_1pct_jev_mock_rescaled.csv')


def standardize(values, ddof=0):
    """Return column-wise z-scores of ``values``.

    Raises:
        ValueError: if a value is not finite or a column is constant.
    """
    values = np.asarray(values, dtype=np.float64)
    spread = values.std(axis=0, ddof=ddof)
    if not np.isfinite(values).all() or np.any(spread < 1e-12):
        raise ValueError('Non-finite or constant predictions')
    return (values - values.mean(axis=0)) / spread


def calibrate(values):
    """Map each column of ``values`` to the working target mean and SD."""
    return MOMENTS[:, 0] + MOMENTS[:, 1] * standardize(values)


def ccc(y_true, y_pred):
    """Concordance correlation coefficient, computed column by column."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    true_mean, pred_mean = y_true.mean(0), y_pred.mean(0)
    covariance = np.mean((y_true - true_mean) * (y_pred - pred_mean), axis=0)
    denominator = (y_true.var(0) + y_pred.var(0)
                   + (true_mean - pred_mean) ** 2)
    return 2 * covariance / denominator


def _check_ids(frame):
    """Raise ``ValueError`` unless ``frame.id`` is unique and complete."""
    if not frame.id.is_unique or frame.id.isna().any():
        raise ValueError('IDs must be unique and non-missing')


def evaluate(predictions, labels):
    """Score a prediction CSV against a label CSV.

    Two scores are returned: one where predictions are re-calibrated on the
    labelled rows only, and one where they are calibrated on the full file.

    Args:
        predictions: path of a CSV with ``id`` and the target columns.
        labels: path of a CSV with ``id`` and the target columns.
    """
    pred, true = pd.read_csv(predictions), pd.read_csv(labels)
    _check_ids(pred)
    _check_ids(true)
    merged = true.merge(pred, on='id', how='left', suffixes=('_y', '_p'),
                        validate='one_to_one')
    y_true = merged[[c + '_y' for c in COLS]].to_numpy(float)
    y_pred = merged[[c + '_p' for c in COLS]].to_numpy(float)
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError('Missing or invalid target/prediction values')

    local = ccc(y_true, calibrate(y_pred))
    full = calibrate(pred[COLS].to_numpy(float))
    full_on_labels = (pd.DataFrame(full, columns=COLS, index=pred.id)
                      .loc[true.id].to_numpy())
    return {
        'rows': len(true),
        'mock_moment_matched': dict(zip('VA', local.tolist(), strict=True)),
        'full_test_moment_matched': dict(
            zip('VA', ccc(y_true, full_on_labels).tolist(),
                strict=True)),
    }


def main():
    """Command-line entry point: print the scores as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.labels), indent=2))


if __name__ == '__main__':
    main()
