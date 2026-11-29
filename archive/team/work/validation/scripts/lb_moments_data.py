"""Shared loader: leaderboard scores (transcribed), submission columns, and the 1% mock aligned to test ids."""
import glob, os
import numpy as np, pandas as pd

W = '/home/nucrow/W/HiParis/Hickathon/work'
LB = {  # interim scores transcribed from the leaderboard screenshots (2026-11-29)
    'V': {'W1_principal.csv': 0.36, 'B4_quartile4.csv': 0.10, 'proxy_x2.5.csv': 0.26, 'submission_P4_phi.csv': 0.18,
          'submission_two_feature.csv': 0.43, 'submission_M3.csv': 0.28, 'submission_lightgbm.csv': 0.26,
          'two_feature_rescaled.csv': 0.54,
          'two_feature_rescaled_m045_s070.csv': 0.49, 'two_feature_rescaled_m057_s070.csv': 0.33},
    'A': {'W1_principal.csv': 0.15, 'submission_gam.csv': 0.23, 'arousal_ridge_stack_nrc.csv': 0.24,
          'T1_rangnormal.csv': 0.16, 'proxy_x2.5.csv': 0.15, 'submission_two_feature.csv': 0.23,
          'submission_M3.csv': 0.12, 'submission_lightgbm.csv': 0.09, 'two_feature_rescaled.csv': 0.60,
          'two_feature_rescaled_m045_s070.csv': 0.44, 'two_feature_rescaled_m057_s070.csv': 0.50},
}
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}


def load():
    subs = {os.path.basename(f): pd.read_csv(f) for f in sorted(glob.glob(f'{W}/submissions/*.csv'))
            + sorted(glob.glob(f'{W}/submissions/candidates/two_feature_rescaled_m0*.csv'))}
    subs = {f: d for f, d in subs.items() if list(d.columns[:1]) == ['id']}  # skip leaderboard_scores.csv etc.
    ids = next(iter(subs.values())).id.values
    X = {k: pd.DataFrame({f: d[COL[k]].values.astype(float) for f, d in subs.items()}) for k in COL}
    mock = pd.read_csv(f'{W}/validation/y_test_1pct_mock.csv')
    pos = pd.Series(np.arange(len(ids)), index=ids).loc[mock.id].values
    return dict(LB=LB, X=X, mock=mock, pos=pos, mockvals=mock,
                scored={k: [f for f in LB[k] if f in X[k]] for k in LB})
