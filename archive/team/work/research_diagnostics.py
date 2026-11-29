"""Evaluate fixed predictions against alternate proxy labels; no training."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from research_audit import ccc, OUT, HERE


def metrics(x, y):
    return {"pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(pd.Series(x).corr(pd.Series(y), method="spearman")),
            "ccc_raw": ccc(x, y)}


def main():
    scores = pd.read_parquet(OUT / "uncalibrated_proxy_scores.parquet")
    generic = pd.read_parquet(HERE / "validation" / "val_labels_samB.parquet")
    generic = generic.merge(scores, on=["id", "source"], validate="one_to_one")
    report = {"generic_prompt_n": len(generic), "generic_prompt": {}, "negation_reflection_5k": {}}
    for axis, label in (("V", "valence_raw"), ("A", "arousal_raw")):
        report["generic_prompt"][axis] = {}
        for method in ("existing_E2_frozen_reference", "E2_plus_knn_equal_rank"):
            m = metrics(generic[f"{method}_{axis}"], generic[label]/4)
            report["generic_prompt"][axis][method] = {k:v for k,v in m.items() if k != "ccc_raw"}
    # Exact reflection of in-scope word valences about 0.5 using sufficient statistics.
    # This deliberately uses no fitted coefficients or validation-selected thresholds.
    df = pd.read_parquet(HERE / "validation" / "val5k_feats.parquet")
    original = df.nrc_V_mean.to_numpy()
    corrected = (df.nrc_V_mean + df.ctx_negation_scope_hit_fraction *
                 (1 - 2*df.ctx_negation_scope_valence_mean)).to_numpy()
    report["negation_reflection_5k"] = {"original": metrics(original, df.V_proxy),
                                        "reflected": metrics(corrected, df.V_proxy)}
    # Does the current, saved distribution prior alone explain weak CCC?
    eb = pd.read_csv(HERE / "ext" / "emobank.csv")
    labels = pd.read_csv(HERE / "validation" / "y_test_1pct_mock.csv")
    merged = scores.merge(labels, on="id", validate="one_to_one")
    report["mock_fixed_prior_ccc"] = {}
    for axis, label in (("V", "valence_chunks_weighted_mean"), ("A", "arousal_chunks_weighted_mean")):
        report["mock_fixed_prior_ccc"][axis] = {}
        for method in ("existing_E2_frozen_reference", "E2_plus_knn_equal_rank"):
            # Reproduce current batch rank mapping; no eval target moments are used.
            q = (merged[f"{method}_{axis}"].rank(method="average").to_numpy()-.5)/len(merged)
            pred = np.quantile((eb[axis].to_numpy()-1)/4, q)
            report["mock_fixed_prior_ccc"][axis][method] = ccc(pred, merged[label])
    (OUT / "additional_diagnostics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
