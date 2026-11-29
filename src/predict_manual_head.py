"""Predict the manual Ridge/LightGBM blend from the 636 packaged features.

The 636 features are 372 baseline columns (``full_base.parquet``) plus 264
token-model features (``tokfeat_base_all_tm16.parquet``). Each target is a
z-scored blend of a Ridge and a LightGBM prediction, calibrated to the
working moments and clipped to [0, 1]. The output is checked against the
archived submission.

Usage:
    python src/predict_manual_head.py [--model-dir DIR] [--output PATH]
"""
import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from config import (
    DATA_DIR,
    MODEL_DIR,
    MOMENTS,
    OUTPUT_DIR,
    PREDICTION_DIR,
    SUBMISSION_TEMPLATE,
    TARGET_COLUMNS,
    TARGETS,
    load_json,
)
from train_manual_head import preprocess

BASE_FEATURES = DATA_DIR / 'features' / 'full_base.parquet'
TOKEN_FEATURES = DATA_DIR / 'features' / 'tokfeat_base_all_tm16.parquet'
REFERENCE = PREDICTION_DIR / 'pred_test_v3_manual_blend.csv'
TOLERANCE = 1e-5


def load_models(model_dir):
    """Load the preprocessor, blend weights and per-target models."""
    return dict(
        prep=joblib.load(model_dir / 'preprocessor.joblib'),
        fit=json.loads((model_dir / 'fit.json').read_text()),
        ridge={t: joblib.load(model_dir / f'ridge_{t}.joblib')
               for t in TARGETS},
        tree={t: lgb.Booster(model_file=str(model_dir / f'lightgbm_{t}.txt'))
              for t in TARGETS},
    )


def predict_raw(models, columns, chunk_size):
    """Score all TEST rows; return IDs and (rows, 4) raw model outputs.

    Output columns: V ridge, V tree, A ridge, A tree.
    """
    tokens = (pd.read_parquet(TOKEN_FEATURES,
                              columns=['id'] + columns['token'])
              .set_index('id'))
    if not tokens.index.is_unique:
        raise ValueError('Duplicate token-feature IDs')

    base = pq.ParquetFile(BASE_FEATURES)
    ids, outputs = [], []
    batches = base.iter_batches(batch_size=chunk_size,
                                columns=['id'] + columns['baseline'])
    with threadpool_limits(limits=4):
        for batch in batches:
            frame = batch.to_pandas()
            token_rows = tokens.loc[frame.id]
            x = np.column_stack([
                frame[columns['baseline']].to_numpy(np.float64),
                token_rows[columns['token']].to_numpy(np.float64),
            ])
            x = preprocess(x, models['prep'])
            outputs.append(np.column_stack([
                model.predict(x)
                for target in TARGETS
                for model in (models['ridge'][target],
                              models['tree'][target])
            ]))
            ids.extend(frame.id.tolist())
            print('Predicted', len(ids), flush=True)
    return ids, np.vstack(outputs)


def blend(ids, raw, fit):
    """Blend, calibrate and clip the raw outputs into a submission."""
    raw = (raw - raw.mean(0)) / raw.std(0)
    submission = pd.DataFrame({'id': ids})
    for j, target in enumerate(TARGETS):
        weight = fit[target]['ridge_weight']
        z = weight * raw[:, 2 * j] + (1 - weight) * raw[:, 2 * j + 1]
        z = (z - z.mean()) / (z.std(ddof=1) + 1e-12)
        submission[TARGET_COLUMNS[j]] = np.clip(
            MOMENTS[j, 0] + MOMENTS[j, 1] * z, 0, 1)
    return submission


def compare_with_reference(submission):
    """Return the max absolute difference to the archived submission."""
    reference = pd.read_csv(REFERENCE)
    assert submission.id.equals(reference.id)
    error = np.max(np.abs(submission[TARGET_COLUMNS].to_numpy()
                          - reference[TARGET_COLUMNS].to_numpy()), axis=0)
    return dict(rows=len(submission),
                max_absolute_difference=dict(
                    zip(TARGETS, error.tolist(), strict=True)),
                matches_to_1e_5=bool((error < TOLERANCE).all()))


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--model-dir', type=Path,
                        default=MODEL_DIR / 'manual_head')
    parser.add_argument('--output', type=Path,
                        default=OUTPUT_DIR
                        / 'reproduced_manual_from_features.csv')
    parser.add_argument('--chunk-size', type=int, default=30000)
    args = parser.parse_args()

    models = load_models(args.model_dir)
    ids, raw = predict_raw(models, load_json('manual_feature_columns'),
                           args.chunk_size)
    submission = blend(ids, raw, models['fit'])
    template = pd.read_csv(SUBMISSION_TEMPLATE, usecols=['id'])
    submission = template.merge(submission, on='id', how='left',
                                validate='one_to_one')
    assert submission[TARGET_COLUMNS].notna().all().all()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, float_format='%.12f')
    result = compare_with_reference(submission)
    args.output.with_suffix('.verification.json').write_text(
        json.dumps(result, indent=2))
    if not result['matches_to_1e_5']:
        raise ValueError('Refit predictions drift from archived output: '
                         f'{result["max_absolute_difference"]}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
