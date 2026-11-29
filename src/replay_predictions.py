"""Rebuild both archived submissions from their frozen model outputs.

* Manual blend: Ridge/LightGBM blend (0.2/0.8 for V, 0.7/0.3 for A) of the
  frozen per-model scores, calibrated and clipped to [0, 1].
* Ashot identity: the frozen expert scores, calibrated.

Each rebuilt file is compared with the archived submission and the run
fails if they differ. No model is fitted.

Usage:
    python src/replay_predictions.py [--output-dir DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    MOMENTS,
    OUTPUT_DIR,
    PREDICTION_DIR,
    ROOT,
    SUBMISSION_TEMPLATE,
    TARGET_COLUMNS,
)
from metrics import calibrate

MANUAL_COMPONENTS = DATA_DIR / 'frozen' / 'full_manual_components.parquet'
ASHOT_RAW = (ROOT / 'archive' / 'ashot' / 'results' / '08_full_test'
             / 'full_raw.csv')
RIDGE_WEIGHTS = {'V': 0.2, 'A': 0.7}
TOLERANCE = 2e-11


def manual_blend(template):
    """Blend frozen Ridge/LightGBM scores into the manual submission."""
    components = (pd.read_parquet(MANUAL_COMPONENTS).set_index('id')
                  .loc[template.id])
    raw = np.column_stack([
        weight * components[f'{target}_ridge']
        + (1 - weight) * components[f'{target}_lgbm']
        for target, weight in RIDGE_WEIGHTS.items()
    ])
    # The original script used the sample SD (ddof=1); keep it exactly.
    z = (raw - raw.mean(0)) / (raw.std(0, ddof=1) + 1e-12)
    blend = template.copy()
    blend[TARGET_COLUMNS] = np.clip(MOMENTS[:, 0] + MOMENTS[:, 1] * z, 0, 1)
    return blend


def ashot_identity(template):
    """Calibrate Ashot's frozen expert scores into a submission."""
    raw = pd.read_csv(ASHOT_RAW).set_index('id').loc[template.id]
    submission = template.copy()
    submission[TARGET_COLUMNS] = calibrate(
        raw[['experts_V', 'experts_A']].to_numpy())
    return submission


def check_and_save(name, frame, archived, output_dir):
    """Write ``frame`` and verify it against the archived submission."""
    frame.to_csv(output_dir / f'{name}.csv', index=False,
                 float_format='%.12f')
    reference = pd.read_csv(PREDICTION_DIR / archived)
    assert reference.id.equals(frame.id)
    error = float(np.max(np.abs(reference[TARGET_COLUMNS].to_numpy()
                                - frame[TARGET_COLUMNS].to_numpy())))
    if error > TOLERANCE:
        raise ValueError(f'{name} does not reproduce: {error}')
    return dict(rows=len(frame), maximum_absolute_difference=error,
                mean=frame[TARGET_COLUMNS].mean().to_dict(),
                population_sd=frame[TARGET_COLUMNS].std(ddof=0).to_dict())


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT_DIR / 'replay')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    template = pd.read_csv(SUBMISSION_TEMPLATE, usecols=['id'])
    jobs = [
        ('pred_test_v3_manual_blend', manual_blend(template),
         'pred_test_v3_manual_blend.csv'),
        ('ashot_experts_identity', ashot_identity(template),
         'ashot_01_experts_identity.csv'),
    ]
    report = {name: check_and_save(name, frame, archived, args.output_dir)
              for name, frame, archived in jobs}
    (args.output_dir / 'verification.json').write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
