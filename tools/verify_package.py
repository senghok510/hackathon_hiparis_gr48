"""Validate packaged final artifacts, split separation, and relocated replay.

Runs entirely offline with no network calls. Verifies:
  1. Prediction CSV schemas, template ID alignment, finiteness, and [0, 1] bounds.
  2. Independent CCC recomputation against the rescaled 1% validation-proxy file.
  3. Zero ID and normalized-text overlap between manual annotations and mock set.
  4. Recovered Ridge/LightGBM weights and alphas in ``models/manual_head/fit.json``.
  5. Numerical agreement of reproduced outputs in ``outputs/`` vs. ``predictions/``.
  6. Relocated replay execution from an isolated temporary directory.
  7. Resolution of all local markdown links in ``README.md`` and ``docs/*.md``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import COLS, MOMENTS, evaluate, resolve_eval_labels_path  # noqa: E402

EXPECTED_TEST_ROWS = 372_812
_WS_RE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    """Casefold and collapse whitespace for exact-text split auditing."""
    return _WS_RE.sub(" ", str(value).casefold()).strip()


def main() -> None:
    """Execute all offline repository verification checks."""
    result: dict = {}
    eval_labels_path = resolve_eval_labels_path()

    template = pd.read_csv(ROOT / "data" / "y_test_zero.csv")
    if len(template) != EXPECTED_TEST_ROWS or not template["id"].is_unique:
        raise ValueError("Template y_test_zero.csv failed row count or uniqueness check")

    evaluations = []
    for path in sorted((ROOT / "predictions").glob("*.csv")):
        pred_df = pd.read_csv(path)
        assert list(pred_df) == list(template) and pred_df["id"].equals(template["id"])
        values = pred_df[COLS].to_numpy(dtype=np.float64)
        assert np.isfinite(values).all() and ((values >= 0.0) & (values <= 1.0)).all()
        metrics_out = evaluate(path, eval_labels_path)
        for scope in ("mock_moment_matched", "full_test_moment_matched"):
            for target in "VA":
                evaluations.append(
                    {
                        "file": path.name,
                        "target": target,
                        "scope": scope,
                        "ccc": metrics_out[scope][target],
                    }
                )
        result[path.name] = {
            "rows": len(pred_df),
            "schema": True,
            "template_ids": True,
            "finite_bounded": True,
            "mean": values.mean(axis=0).tolist(),
            "population_sd": values.std(axis=0).tolist(),
        }

    pd.DataFrame(evaluations).to_csv(
        ROOT / "results" / "final_method_ccc.csv", index=False
    )

    identity = pd.read_csv(ROOT / "predictions" / "ashot_01_experts_identity.csv")
    tanh = pd.read_csv(ROOT / "predictions" / "ashot_02_experts_tanh_A.csv")
    assert identity[COLS[0]].equals(tanh[COLS[0]])

    # Independently recompute CCC via 1 - MSE / denom after known-moment matching.
    y_eval = pd.read_csv(eval_labels_path)
    y_true = y_eval[COLS].to_numpy(dtype=np.float64)
    for filename in ("pred_test_v3_manual_blend.csv", "ashot_01_experts_identity.csv"):
        pred_vals = (
            pd.read_csv(ROOT / "predictions" / filename)
            .set_index("id")
            .loc[y_eval["id"], COLS]
            .to_numpy(dtype=np.float64)
        )
        calibrated = (
            MOMENTS[:, 0]
            + MOMENTS[:, 1] * (pred_vals - pred_vals.mean(axis=0)) / pred_vals.std(axis=0)
        )
        ccc_recomputed = 1.0 - np.mean((y_true - calibrated) ** 2, axis=0) / (
            y_true.var(axis=0)
            + calibrated.var(axis=0)
            + (y_true.mean(axis=0) - calibrated.mean(axis=0)) ** 2
        )
        expected = evaluate(ROOT / "predictions" / filename, eval_labels_path)[
            "mock_moment_matched"
        ]
        assert np.max(np.abs(ccc_recomputed - np.array([expected["V"], expected["A"]]))) < 1e-12

    # Audit zero ID and normalized-text overlap between annotations and mock set.
    manual = pd.read_csv(ROOT / "data" / "training" / "annotation_rows.csv")
    groups = pd.read_csv(ROOT / "data" / "evaluation" / "evaluation_groups.csv")
    assert not (set(manual["id"]) & set(y_eval["id"]))
    assert not (set(manual["clean_text"].map(normalize_text)) & set(groups["text_group"]))
    labels = (
        pd.read_csv(ROOT / "data" / "training" / "manual_V_A_annotation.csv")
        .set_index("id")
        .loc[manual["id"]]
    )
    assert np.array_equal(
        manual[["V", "A"]].to_numpy(), labels[["valence", "arousal"]].to_numpy()
    )
    result["separation"] = {
        "annotation_rows": len(manual),
        "annotation_text_groups": int(manual["clean_text"].map(normalize_text).nunique()),
        "mock_rows": len(y_eval),
        "mock_text_groups": int(groups["text_group"].nunique()),
        "id_overlap": 0,
        "exact_text_overlap": 0,
    }

    fitted = json.loads((ROOT / "models" / "manual_head" / "fit.json").read_text())
    assert abs(fitted["V"]["ridge_weight"] - 0.2) < 1e-12
    assert abs(fitted["A"]["ridge_weight"] - 0.7) < 1e-12
    assert np.isclose(fitted["V"]["ridge_alpha"], 562.341325190349)
    assert fitted["A"]["ridge_alpha"] == 1000
    result["recovered_training_selection"] = fitted

    for name, archived in (
        ("reproduced_manual_from_features.csv", "pred_test_v3_manual_blend.csv"),
        ("reproduced_ashot_identity.csv", "ashot_01_experts_identity.csv"),
    ):
        reproduced = pd.read_csv(ROOT / "outputs" / name)
        ref = pd.read_csv(ROOT / "predictions" / archived)
        assert reproduced["id"].equals(ref["id"])
        error = np.max(
            np.abs(reproduced[COLS].to_numpy() - ref[COLS].to_numpy()), axis=0
        )
        assert (error < 5e-7).all(), (name, error)
        result[name] = {
            "maximum_absolute_difference": dict(zip("VA", error.tolist())),
            "all_test_rows": True,
        }

    # Relocate the replay dependency set via hardlinks and run from an unrelated cwd.
    with tempfile.TemporaryDirectory(
        prefix="hiparis-portability-", dir=ROOT / "verification"
    ) as temp:
        dest = Path(temp) / "moved_package"
        shutil.copytree(
            ROOT / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__")
        )
        deps = [
            "data/y_test_zero.csv",
            "data/frozen/full_manual_components.parquet",
            "archive/ashot/results/08_full_test/full_raw.csv",
            "predictions/pred_test_v3_manual_blend.csv",
            "predictions/ashot_01_experts_identity.csv",
        ]
        for rel in deps:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / rel, target)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, str(dest / "src" / "replay_predictions.py")],
            cwd=temp,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        result["relocated_replay"] = json.loads(proc.stdout)

    # Verify all local relative markdown links resolve.
    missing_links = []
    for doc_path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", doc_path.read_text()):
            link = link.strip("<>")
            if "://" in link or link.startswith("#"):
                continue
            target = doc_path.parent / urllib.parse.unquote(link.split("#")[0])
            if not target.exists():
                missing_links.append(
                    {"file": str(doc_path.relative_to(ROOT)), "link": link}
                )
    assert not missing_links, missing_links

    result["authored_document_links"] = "all resolve"
    result["upstream_token_checkpoint"] = (
        "not included; final feature exports and final head reproduction are included"
    )
    (ROOT / "verification" / "package_checks.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
