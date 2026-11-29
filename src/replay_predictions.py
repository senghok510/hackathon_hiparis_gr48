"""Reproduce both final archived prediction outputs from frozen components on CPU.

Reads frozen model component scores, applies the exact archived blending and
moment-calibration rules, writes replayed CSVs, and verifies numerical agreement
against ``predictions/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import COLS, ROOT, calibrate, calibrate_sample_sd

# Historical manual-CV blend weights: (ridge_weight, lgbm_weight).
MANUAL_V_WEIGHTS = (0.2, 0.8)
MANUAL_A_WEIGHTS = (0.7, 0.3)
REPLAY_TOLERANCE = 2e-11


def replay_outputs(output_dir: Path) -> dict:
    """Reconstruct and verify both final submissions from frozen components."""
    output_dir.mkdir(parents=True, exist_ok=True)
    template = pd.read_csv(ROOT / "data" / "y_test_zero.csv", usecols=["id"])

    comp = (
        pd.read_parquet(ROOT / "data" / "frozen" / "full_manual_components.parquet")
        .set_index("id")
        .loc[template["id"]]
    )
    raw_manual = np.column_stack(
        [
            MANUAL_V_WEIGHTS[0] * comp["V_ridge"]
            + MANUAL_V_WEIGHTS[1] * comp["V_lgbm"],
            MANUAL_A_WEIGHTS[0] * comp["A_ridge"]
            + MANUAL_A_WEIGHTS[1] * comp["A_lgbm"],
        ]
    )
    manual_df = template.copy()
    manual_df[COLS] = calibrate_sample_sd(raw_manual)

    raw_ashot = (
        pd.read_csv(
            ROOT / "archive" / "ashot" / "results" / "08_full_test" / "full_raw.csv"
        )
        .set_index("id")
        .loc[template["id"]]
    )
    ashot_df = template.copy()
    ashot_df[COLS] = calibrate(raw_ashot[["experts_V", "experts_A"]].to_numpy())

    report = {}
    targets = [
        ("pred_test_v3_manual_blend", manual_df, "pred_test_v3_manual_blend.csv"),
        ("ashot_experts_identity", ashot_df, "ashot_01_experts_identity.csv"),
    ]
    for name, frame, archived_name in targets:
        out_path = output_dir / f"{name}.csv"
        frame.to_csv(out_path, index=False, float_format="%.12f")
        ref = pd.read_csv(ROOT / "predictions" / archived_name)
        if not ref["id"].equals(frame["id"]):
            raise ValueError(f"ID alignment mismatch for {name}")
        error = float(
            np.max(np.abs(ref[COLS].to_numpy() - frame[COLS].to_numpy()))
        )
        if error > REPLAY_TOLERANCE:
            raise ValueError(f"{name} does not reproduce within tolerance: {error}")
        report[name] = {
            "rows": len(frame),
            "maximum_absolute_difference": error,
            "mean": frame[COLS].mean().to_dict(),
            "population_sd": frame[COLS].std(ddof=0).to_dict(),
        }

    (output_dir / "verification.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    """CLI entry point for frozen-component prediction replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "replay",
        help="Directory where replayed CSVs and verification report are written.",
    )
    args = parser.parse_args()
    report = replay_outputs(args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
