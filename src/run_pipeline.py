"""One-command demo: train and predict on a small slice of the raw data.

This is the entry point for the live code assessment. With the default
``--nrows 10000`` it:

    1. reads the first 10,000 TRAIN rows and trains the expert model
       (weak supervision from linguistic anchors, no target labels);
    2. reads the first 10,000 TEST rows and predicts valence and arousal
       with the freshly trained model;
    3. also predicts the same rows with the archived final model, so the
       two can be compared;
    4. writes both prediction files to ``outputs/demo/`` and prints a short
       summary.

Calibration (mean/SD matching) is done on the rows that were scored, so
scores on a 10,000-row slice are not identical to full-TEST scores.

Usage:
    python src/run_pipeline.py                 # 10,000 rows
    python src/run_pipeline.py --nrows 2000    # faster check
    python src/run_pipeline.py --train train.csv --test test.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import ASHOT_MODEL, OUTPUT_DIR, TARGET_COLUMNS
from predict_ashot import run as predict
from train_ashot import train


def summarise(path):
    """Print row count, mean and SD of each target in a prediction file."""
    frame = pd.read_csv(path)
    print(f'  {path.name}: {len(frame)} rows')
    for column in TARGET_COLUMNS:
        values = frame[column]
        print(f'    {column}: mean={values.mean():.3f} '
              f'sd={values.std(ddof=0):.3f} '
              f'min={values.min():.3f} max={values.max():.3f}')


def correlation(path_a, path_b):
    """Pearson correlation of each target between two prediction files."""
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    assert a.id.equals(b.id)
    return {column: float(np.corrcoef(a[column], b[column])[0, 1])
            for column in TARGET_COLUMNS}


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--nrows', type=int, default=10000,
                        help='rows read from each of TRAIN and TEST')
    parser.add_argument('--train', type=Path, default=None,
                        help='TRAIN CSV (default: data/raw/x_train_final)')
    parser.add_argument('--test', type=Path, default=None,
                        help='TEST CSV (default: data/raw/x_test_final)')
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT_DIR / 'demo')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    out = args.output_dir
    start = time.time()

    print(f'[1/3] Training on the first {args.nrows} TRAIN rows')
    model_path = train(input_path=args.train,
                       output_path=out / 'model.joblib',
                       sample_n=args.nrows, nrows=args.nrows,
                       threads=args.threads)

    print(f'[2/3] Predicting the first {args.nrows} TEST rows')
    fresh = predict(input_path=args.test,
                    output_path=out / 'predictions_fresh_model.csv',
                    model_path=model_path, nrows=args.nrows,
                    threads=args.threads)
    archived = predict(input_path=args.test,
                       output_path=out / 'predictions_final_model.csv',
                       model_path=ASHOT_MODEL, nrows=args.nrows,
                       threads=args.threads)

    print('[3/3] Summary')
    summarise(fresh)
    summarise(archived)
    for column, r in correlation(fresh, archived).items():
        print(f'  fresh vs final model correlation, {column}: {r:.3f}')
    print(f'Done in {time.time() - start:.0f}s. Files in {out}')


if __name__ == '__main__':
    main()
