"""Refit the historical final regression head from packaged 636D feature matrices.

Preprocessing (median imputation, 1,000-quantile Gaussian transform, and
StandardScaler) fits on unlabeled pool features only. Supervised Ridge and
LightGBM models fit solely on the 622 human-annotated rows.

Default blend weights match the historically chosen 10-fold manual-CV weights
(Ridge/LightGBM 0.2/0.8 for V and 0.7/0.3 for A). Passing ``--redo-cv``
reconstructs the 10-fold blend-weight search; no validation-proxy targets are
loaded.
"""

from __future__ import annotations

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

from metrics import ROOT

ALPHAS = np.logspace(-2, 5, 29)
EXPECTED_FEATURES = 636
EXPECTED_ANNOTATION_ROWS = 622
DEFAULT_RIDGE_WEIGHTS = (0.2, 0.7)
QUANTILE_SEED = 0
CV_SEED = 1
NUM_BOOST_ROUNDS = 300
LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 7,
    "min_data_in_leaf": 15,
    "feature_fraction": 0.3,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "verbose": -1,
    "num_threads": 8,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
}


def impute_non_finite(values: np.ndarray, median: np.ndarray) -> np.ndarray:
    """Replace NaN or infinite entries with column-wise training medians."""
    return np.where(np.isfinite(values), values, median)


def fit_tree(features: np.ndarray, target: np.ndarray) -> lgb.Booster:
    """Train a deterministic LightGBM regression booster with fixed seeds."""
    dataset = lgb.Dataset(features, target)
    return lgb.train(LGBM_PARAMS, dataset, num_boost_round=NUM_BOOST_ROUNDS)


def select_blend_weight_cv(features: np.ndarray, target: np.ndarray) -> float:
    """Select Ridge vs. LightGBM blend weight via 10-fold OOF Pearson correlation."""
    n_rows = len(target)
    oof_ridge = np.zeros(n_rows, dtype=np.float64)
    oof_tree = np.zeros(n_rows, dtype=np.float64)
    splitter = KFold(n_splits=10, shuffle=True, random_state=CV_SEED)
    for train_idx, val_idx in splitter.split(features):
        oof_ridge[val_idx] = (
            RidgeCV(alphas=ALPHAS)
            .fit(features[train_idx], target[train_idx])
            .predict(features[val_idx])
        )
        oof_tree[val_idx] = fit_tree(
            features[train_idx], target[train_idx]
        ).predict(features[val_idx])

    z_ridge = (oof_ridge - oof_ridge.mean()) / oof_ridge.std()
    z_tree = (oof_tree - oof_tree.mean()) / oof_tree.std()
    return float(
        max(
            np.linspace(0.0, 1.0, 11),
            key=lambda w: np.corrcoef(w * z_ridge + (1.0 - w) * z_tree, target)[0, 1],
        )
    )


def main() -> None:
    """CLI entry point for refitting the annotated Ridge/LightGBM regression head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=ROOT / "data" / "training" / "manual_head_inputs.npz",
        help="Path to packaged 636D pool and manual annotation NPZ archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "refit_manual_head",
        help="Directory where fitted preprocessor and models are saved.",
    )
    parser.add_argument(
        "--redo-cv",
        action="store_true",
        help="Re-run 10-fold manual cross-validation to recover blend weights.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.inputs, allow_pickle=False)
    pool = data["pool_features"]
    x_manual = data["manual_features"]
    y_manual = data["manual_labels"]
    if (
        pool.shape[1] != EXPECTED_FEATURES
        or x_manual.shape[1] != EXPECTED_FEATURES
        or y_manual.shape != (EXPECTED_ANNOTATION_ROWS, 2)
    ):
        raise ValueError(
            f"Unexpected input shapes: pool={pool.shape}, "
            f"manual={x_manual.shape}, labels={y_manual.shape}"
        )

    pool_clean = np.where(np.isfinite(pool), pool, np.nan)
    median = np.nanmedian(pool_clean, axis=0)
    pool_filled = impute_non_finite(pool_clean, median)

    qt = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="normal",
        subsample=10**6,
        random_state=QUANTILE_SEED,
    )
    pool_quantiles = qt.fit_transform(pool_filled)
    scaler = StandardScaler().fit(pool_quantiles)
    x_transformed = np.nan_to_num(
        scaler.transform(qt.transform(impute_non_finite(x_manual, median)))
    )

    joblib.dump(
        {"median": median, "quantiles": qt, "scaler": scaler},
        args.output_dir / "preprocessor.joblib",
    )

    result = {
        "python": platform.python_version(),
        "rows": EXPECTED_ANNOTATION_ROWS,
        "features": EXPECTED_FEATURES,
        "weights_source": "historical manual 10-fold OOF selection",
    }
    with threadpool_limits(limits=8):
        for idx, target_name in enumerate("VA"):
            target_col = y_manual[:, idx]
            weight = (
                select_blend_weight_cv(x_transformed, target_col)
                if args.redo_cv
                else DEFAULT_RIDGE_WEIGHTS[idx]
            )
            ridge_model = RidgeCV(alphas=ALPHAS).fit(x_transformed, target_col)
            joblib.dump(ridge_model, args.output_dir / f"ridge_{target_name}.joblib")
            fit_tree(x_transformed, target_col).save_model(
                str(args.output_dir / f"lightgbm_{target_name}.txt")
            )
            result[target_name] = {
                "ridge_weight": float(weight),
                "lightgbm_weight": float(1.0 - weight),
                "ridge_alpha": float(ridge_model.alpha_),
            }
            print(target_name, result[target_name], flush=True)

    (args.output_dir / "fit.json").write_text(json.dumps(result, indent=2))
    print("Saved", args.output_dir)


if __name__ == "__main__":
    main()
