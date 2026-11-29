"""Check a calibration hypothesis without estimating parameters from proxy labels.

The scenario preserves proxy ordering but replaces its marginal with EmoBank's
fixed external marginal. Scenario results are counterfactual diagnostics, not
estimates of official target statistics and not official leaderboard scores.
"""
import json
import numpy as np
import pandas as pd
from research_audit import HERE, OUT, ccc


def qmap(x, target):
    q = (pd.Series(x).rank(method="average").to_numpy()-.5)/len(x)
    return np.quantile(target, q)


def main():
    labels = pd.read_csv(HERE / "validation" / "y_test_1pct_mock.csv")
    eb = pd.read_csv(HERE / "ext" / "emobank.csv")
    rows, stats = [], []
    files = ["submission_two_feature.csv", "submission_two_feature_provided.csv", "pred_test_labelfree_E2.csv"]
    for file in files:
        p = pd.read_csv(HERE / "out" / file)
        joined = p.merge(labels, on="id", suffixes=("_p", "_y"), validate="one_to_one")
        for axis, col in zip("VA", ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]):
            x, y = joined[col+"_p"].to_numpy(), joined[col+"_y"].to_numpy()
            prior = (eb[axis].to_numpy()-1)/4
            y_eb, x_eb = qmap(y, prior), qmap(x, prior)
            rows.append(dict(file=file, axis=axis, pearson_proxy=np.corrcoef(x,y)[0,1],
                             CCC_proxy=ccc(x,y), CCC_if_labels_EB_shaped=ccc(x,y_eb),
                             CCC_both_EB_shaped=ccc(x_eb,y_eb)))
            stats.append(dict(file=file, axis=axis, n=len(p), mean=p[col].mean(), sd=p[col].std(ddof=0),
                              min=p[col].min(), max=p[col].max(), frac0=p[col].eq(0).mean(), frac1=p[col].eq(1).mean()))
    pd.DataFrame(rows).to_csv(OUT / "leaderboard_scale_scenarios.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "submission_distributions.csv", index=False)
    metadata = {"user_reported_leaderboard": {"V": .43, "A": .23},
                "submitted_variant_unconfirmed": True,
                "scenario": "proxy label ranks preserved; fixed external EmoBank marginal imposed",
                "official_target_statistics_inferred": False}
    (OUT / "leaderboard_context.json").write_text(json.dumps(metadata, indent=2))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
