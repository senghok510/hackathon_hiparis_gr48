"""Refit the final regression head on the 622 annotated rows.

Features (636 per row) come from ``data/training/manual_head_inputs.npz``.
Preprocessing (median imputation, normal quantile transform, scaling) is
fitted on the pool rows' FEATURES only; the Ridge and LightGBM models are
fitted on the 622 annotation rows. By default the historical blend weights
are used; ``--redo-cv`` re-selects them with the original 10-fold CV.

Usage:
    python src/train_manual_head.py [--redo-cv] [--output-dir DIR]
"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from config import DATA_DIR, OUTPUT_DIR, TARGETS

DEFAULT_INPUTS = DATA_DIR / 'training' / 'manual_head_inputs.npz'
ALPHAS = np.logspace(-2, 5, 29)
N_FEATURES = 636
N_ANNOTATIONS = 622
HISTORICAL_RIDGE_WEIGHTS = {'V': 0.2, 'A': 0.7}
LIGHTGBM_PARAMS = dict(
    objective='regression', learning_rate=0.03, num_leaves=7,
    min_data_in_leaf=15, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=8, seed=0,
    deterministic=True, force_row_wise=True)
LIGHTGBM_ROUNDS = 300


def fit_tree(x, y):
    """Train the LightGBM regressor with the fixed final parameters."""
    return lgb.train(LIGHTGBM_PARAMS, lgb.Dataset(x, y), LIGHTGBM_ROUNDS)


def fit_preprocessor(pool):
    """Fit median imputation, quantile transform and scaler on ``pool``.

    Returns:
        dict with ``median``, ``quantiles`` and ``scaler``, the format
        expected by ``predict_manual_head.py``.
    """
    pool = np.where(np.isfinite(pool), pool, np.nan)
    median = np.nanmedian(pool, 0)
    filled = np.where(np.isfinite(pool), pool, median)
    quantiles = QuantileTransformer(
        n_quantiles=1000, output_distribution='normal', subsample=10**6,
        random_state=0).fit(filled)
    scaler = StandardScaler().fit(quantiles.transform(filled))
    return dict(median=median, quantiles=quantiles, scaler=scaler)


def preprocess(x, prep):
    """Apply a fitted preprocessor to ``x``."""
    x = np.where(np.isfinite(x), x, prep['median'])
    return np.nan_to_num(
        prep['scaler'].transform(prep['quantiles'].transform(x)))


def select_weight(x, y):
    """Choose the Ridge weight of the blend by 10-fold CV correlation."""
    ridge = np.zeros(len(y))
    tree = np.zeros(len(y))
    folds = KFold(10, shuffle=True, random_state=1)
    for train_idx, valid_idx in folds.split(x):
        ridge[valid_idx] = (RidgeCV(alphas=ALPHAS)
                            .fit(x[train_idx], y[train_idx])
                            .predict(x[valid_idx]))
        tree[valid_idx] = (fit_tree(x[train_idx], y[train_idx])
                           .predict(x[valid_idx]))
    z_ridge = (ridge - ridge.mean()) / ridge.std()
    z_tree = (tree - tree.mean()) / tree.std()

    def correlation(weight):
        blend = weight * z_ridge + (1 - weight) * z_tree
        return np.corrcoef(blend, y)[0, 1]

    return max(np.linspace(0, 1, 11), key=correlation)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT_DIR / 'refit_manual_head')
    parser.add_argument('--redo-cv', action='store_true',
                        help='re-select blend weights by 10-fold CV')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.inputs, allow_pickle=False)
    pool = data['pool_features']
    x_raw, y = data['manual_features'], data['manual_labels']
    assert pool.shape[1] == x_raw.shape[1] == N_FEATURES
    assert y.shape == (N_ANNOTATIONS, 2)

    prep = fit_preprocessor(pool)
    x = preprocess(x_raw, prep)
    joblib.dump(prep, args.output_dir / 'preprocessor.joblib')

    result = dict(python=platform.python_version(), rows=N_ANNOTATIONS,
                  features=N_FEATURES,
                  weights_source='historical manual 10-fold OOF selection')
    with threadpool_limits(limits=8):
        for j, target in enumerate(TARGETS):
            weight = HISTORICAL_RIDGE_WEIGHTS[target]
            if args.redo_cv:
                weight = select_weight(x, y[:, j])
            ridge = RidgeCV(alphas=ALPHAS).fit(x, y[:, j])
            joblib.dump(ridge, args.output_dir / f'ridge_{target}.joblib')
            fit_tree(x, y[:, j]).save_model(
                str(args.output_dir / f'lightgbm_{target}.txt'))
            result[target] = dict(ridge_weight=float(weight),
                                  lightgbm_weight=float(1 - weight),
                                  ridge_alpha=float(ridge.alpha_))
            print(target, result[target], flush=True)

    (args.output_dir / 'fit.json').write_text(json.dumps(result, indent=2))
    print('Saved', args.output_dir)


if __name__ == '__main__':
    main()
