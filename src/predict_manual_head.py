"""Run inference for the annotated Ridge/LightGBM blend from 636D feature tables.

Joins baseline (372D) and token-encoder (264D) Parquet tables by ``id`` in
chunks, applies the saved median/quantile/standardization pipeline, predicts
with saved Ridge and LightGBM heads, and calibrates outputs to working moments.

Supports ``--max-rows`` for fast smoke testing (e.g., 10,000 rows) without
overwriting archived full-test predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from metrics import COLS, ROOT, calibrate_sample_sd


def load_artifacts(model_dir: Path) -> tuple[dict, dict, dict, dict]:
    """Load saved preprocessor, blend metadata, Ridge models, and LightGBM boosters."""
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    fit_meta = json.loads((model_dir / "fit.json").read_text())
    ridge_models = {
        target: joblib.load(model_dir / f"ridge_{target}.joblib") for target in "VA"
    }
    tree_models = {
        target: lgb.Booster(model_file=str(model_dir / f"lightgbm_{target}.txt"))
        for target in "VA"
    }
    return preprocessor, fit_meta, ridge_models, tree_models


def run_inference(
    model_dir: Path,
    chunk_size: int = 30_000,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Run chunked feature assembly, preprocessing, model inference, and calibration."""
    columns_cfg = json.loads(
        (ROOT / "configs" / "manual_feature_columns.json").read_text()
    )
    baseline_cols = columns_cfg["baseline"]
    token_cols = columns_cfg["token"]

    preprocessor, fit_meta, ridge_models, tree_models = load_artifacts(model_dir)
    median = preprocessor["median"]
    quantiles = preprocessor["quantiles"]
    scaler = preprocessor["scaler"]

    base_file = pq.ParquetFile(ROOT / "data" / "features" / "full_base.parquet")
    tok_path = ROOT / "data" / "features" / "tokfeat_base_all_tm16.parquet"
    tok_frame = pd.read_parquet(tok_path, columns=["id"] + token_cols)
    tok_index = pd.Index(tok_frame["id"])
    if not tok_index.is_unique:
        raise ValueError("Duplicate token-feature IDs")
    # Convert token features once to a contiguous float64 matrix for fast batch lookup.
    tok_matrix = tok_frame[token_cols].to_numpy(dtype=np.float64, copy=False)
    del tok_frame

    pred_chunks: list[np.ndarray] = []
    row_ids: list = []
    remaining = max_rows

    with threadpool_limits(limits=4):
        for record_batch in base_file.iter_batches(
            batch_size=chunk_size, columns=["id"] + baseline_cols
        ):
            batch_df = record_batch.to_pandas()
            if remaining is not None:
                if remaining <= 0:
                    break
                batch_df = batch_df.iloc[:remaining]
                remaining -= len(batch_df)

            batch_ids = batch_df["id"].to_numpy()
            tok_positions = tok_index.get_indexer(batch_ids)
            if (tok_positions < 0).any():
                raise KeyError("Missing token features for one or more test IDs")

            x_batch = np.column_stack(
                [
                    batch_df[baseline_cols].to_numpy(dtype=np.float64, copy=False),
                    tok_matrix[tok_positions],
                ]
            )
            x_batch = np.where(np.isfinite(x_batch), x_batch, median)
            x_batch = np.nan_to_num(scaler.transform(quantiles.transform(x_batch)))

            pred_chunks.append(
                np.column_stack(
                    [
                        model.predict(x_batch)
                        for target in "VA"
                        for model in (ridge_models[target], tree_models[target])
                    ]
                )
            )
            row_ids.extend(batch_ids.tolist())
            print(f"Predicted {len(row_ids)} rows", flush=True)

    raw_preds = np.vstack(pred_chunks)
    raw_preds = (raw_preds - raw_preds.mean(axis=0)) / raw_preds.std(axis=0)

    blended = np.column_stack(
        [
            fit_meta[target]["ridge_weight"] * raw_preds[:, idx * 2]
            + (1.0 - fit_meta[target]["ridge_weight"]) * raw_preds[:, idx * 2 + 1]
            for idx, target in enumerate("VA")
        ]
    )
    calibrated = calibrate_sample_sd(blended)
    out = pd.DataFrame(
        {"id": row_ids, COLS[0]: calibrated[:, 0], COLS[1]: calibrated[:, 1]}
    )

    if max_rows is None:
        template = pd.read_csv(ROOT / "data" / "y_test_zero.csv", usecols=["id"])
        out = template.merge(out, on="id", how="left", validate="one_to_one")
        if out[COLS].isna().any().any():
            raise ValueError("Missing predictions after aligning with test template")
    return out


def verify_against_archive(predictions: pd.DataFrame, output_path: Path) -> dict:
    """Verify full-test predictions against the archived manual-blend CSV."""
    ref = pd.read_csv(ROOT / "predictions" / "pred_test_v3_manual_blend.csv")
    if not predictions["id"].equals(ref["id"]):
        raise ValueError("Output IDs do not match archived manual-blend IDs")
    max_err = np.max(
        np.abs(predictions[COLS].to_numpy() - ref[COLS].to_numpy()), axis=0
    )
    result = {
        "rows": len(predictions),
        "max_absolute_difference": dict(zip("VA", max_err.tolist())),
        "matches_to_1e_5": bool((max_err < 1e-5).all()),
    }
    output_path.with_suffix(".verification.json").write_text(
        json.dumps(result, indent=2)
    )
    if not result["matches_to_1e_5"]:
        raise ValueError(f"Refit predictions drift from archived output: {max_err}")
    return result


def main() -> None:
    """CLI entry point for running annotated-head inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models" / "manual_head",
        help="Directory containing saved preprocessor, fit.json, Ridge, and LightGBM files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "reproduced_manual_from_features.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=30_000,
        help="Parquet batch size for streaming inference.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap for quick subset verification (skips full-archive diff).",
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip comparison against predictions/pred_test_v3_manual_blend.csv.",
    )
    args = parser.parse_args()

    out = run_inference(
        model_dir=args.model_dir,
        chunk_size=args.chunk_size,
        max_rows=args.max_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, float_format="%.12f")

    if args.max_rows is None and not args.skip_verification:
        result = verify_against_archive(out, args.output)
        print(json.dumps(result, indent=2))
    else:
        summary = {
            "rows": len(out),
            "output": str(args.output),
            "mean": out[COLS].mean().to_dict(),
            "population_sd": out[COLS].std(ddof=0).to_dict(),
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
