"""Evaluation and calibration utilities for valence and arousal predictions.

Provides Lin's Concordance Correlation Coefficient (CCC), standardization,
and fixed-moment calibration. No model fitting or label-derived calibration
is performed in this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
# Prescribed working target moments: [mean, sd] for Valence (V) and Arousal (A).
MOMENTS = np.array([[0.485, 0.081], [0.518, 0.079]], dtype=np.float64)
STD_EPS = 1e-12


def resolve_eval_labels_path(eval_dir: Path | None = None) -> Path:
    """Return the local rescaled 1% validation-proxy CSV path.

    Checks the canonical clean filename first, then falls back to any matching
    rescaled 1% mock file present in ``data/evaluation/``.
    """
    directory = eval_dir or (ROOT / "data" / "evaluation")
    canonical = directory / "y_test_1pct_mock_rescaled.csv"
    if canonical.exists():
        return canonical
    matches = sorted(directory.glob("y_test_1pct_*mock_rescaled.csv"))
    if matches:
        return matches[0]
    return canonical


def standardize(values: np.ndarray, ddof: int = 0) -> np.ndarray:
    """Standardize array columns to zero mean and unit standard deviation."""
    arr = np.asarray(values, dtype=np.float64)
    sd = arr.std(axis=0, ddof=ddof)
    if not np.isfinite(arr).all() or np.any(sd < STD_EPS):
        raise ValueError("Non-finite or constant predictions")
    return (arr - arr.mean(axis=0)) / sd


def calibrate(values: np.ndarray) -> np.ndarray:
    """Affinely map raw predictions to the prescribed working target moments."""
    return MOMENTS[:, 0] + MOMENTS[:, 1] * standardize(values, ddof=0)


def calibrate_sample_sd(values: np.ndarray) -> np.ndarray:
    """Calibrate with sample SD (ddof=1) and clip to [0, 1].

    Preserves the historical convention used by the manual-blend pipeline.
    """
    arr = np.asarray(values, dtype=np.float64)
    scaled = MOMENTS[:, 0] + MOMENTS[:, 1] * (arr - arr.mean(axis=0)) / (
        arr.std(axis=0, ddof=1) + STD_EPS
    )
    return np.clip(scaled, 0.0, 1.0)


def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute Lin's Concordance Correlation Coefficient per column."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    y_mean = y.mean(axis=0)
    p_mean = p.mean(axis=0)
    cov = np.mean((y - y_mean) * (p - p_mean), axis=0)
    denom = y.var(axis=0) + p.var(axis=0) + (y_mean - p_mean) ** 2
    return 2.0 * cov / denom


def evaluate(predictions: Path, labels: Path) -> dict:
    """Evaluate a submission CSV against validation-proxy targets using Lin's CCC.

    Reports both local (subset moment-matched) and operational (full-test
    moment-matched) CCC for Valence (V) and Arousal (A).
    """
    pred_df = pd.read_csv(predictions)
    label_df = pd.read_csv(labels)
    for frame in (pred_df, label_df):
        if not frame["id"].is_unique or frame["id"].isna().any():
            raise ValueError("IDs must be unique and non-missing")

    merged = label_df.merge(
        pred_df,
        on="id",
        how="left",
        suffixes=("_y", "_p"),
        validate="one_to_one",
    )
    y_true = merged[[f"{col}_y" for col in COLS]].to_numpy(dtype=np.float64)
    y_pred = merged[[f"{col}_p" for col in COLS]].to_numpy(dtype=np.float64)
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Missing or invalid target/prediction values")

    local_ccc = ccc(y_true, calibrate(y_pred))
    full_calibrated = calibrate(pred_df[COLS].to_numpy(dtype=np.float64))
    full_subset = (
        pd.DataFrame(full_calibrated, columns=COLS, index=pred_df["id"])
        .loc[label_df["id"]]
        .to_numpy()
    )
    full_ccc = ccc(y_true, full_subset)
    return {
        "rows": len(label_df),
        "mock_moment_matched": dict(zip("VA", local_ccc.tolist())),
        "full_test_moment_matched": dict(zip("VA", full_ccc.tolist())),
    }


def main() -> None:
    """CLI entry point for evaluating a prediction CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Path to prediction CSV.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=resolve_eval_labels_path(),
        help="Path to rescaled validation-proxy label CSV.",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.labels), indent=2))


if __name__ == "__main__":
    main()
