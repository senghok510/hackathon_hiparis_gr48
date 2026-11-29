"""Label-free inference pipeline: features -> composites (+ optional students) -> calibrated predictions.

Writes a CSV in the leaderboard template format (id, valence_chunks_weighted_mean,
arousal_chunks_weighted_mean) to a LOCAL path. It never submits anything.

Usage: python predict_e2.py <x_csv> <out_csv> [--nrows N] [--no-students]
Calibration assumption (documented, not learned from labels): targets live on [0, 1] with
neutral 0.5; predictions are rank-mapped onto the EmoBank sentence-level distribution
(rescaled 1-5 -> 0-1) and shrunk toward its mean by SHRINK.
"""
import sys, argparse, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lexfeat import LexScorer, rule_features
from composites import composite, robust_z, VAL_SIGNS, ARO_SIGNS

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = f'{HERE}/cache'
EMOBANK = f'{HERE}/ext/emobank.csv'
# The metric is Lin's CCC (confirmed by the organizers): shrinking toward the mean only helps RMSE. For CCC the best
# spread is sqrt(sd_y^2 + mean_gap^2) >= sd_y, so keep the full prior spread (the old RMSE setting was V 0.6 / A 0.7).
SHRINK = {'V': 1.0, 'A': 1.0}


def calibrate(pred, k, eb):
    prior = np.sort((eb[k].values - 1) / 4)
    q = (pd.Series(pred).rank(method='average').values - 0.5) / len(pred)
    x = np.quantile(prior, q)
    return prior.mean() + SHRINK[k] * (x - prior.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('x_csv'); ap.add_argument('out_csv')
    ap.add_argument('--nrows', type=int, default=None); ap.add_argument('--no-students', action='store_true')
    a = ap.parse_args()
    df = pd.read_csv(a.x_csv, nrows=a.nrows)
    df['clean_text'] = df.clean_text.fillna('')
    L = LexScorer(pickle.load(open(f'{CACHE}/word_freq.pkl', 'rb')))
    D = pd.concat([df, L.frame(df), rule_features(df)], axis=1)
    cV, _ = composite(D, VAL_SIGNS); cA, _ = composite(D, ARO_SIGNS)
    zV, zA = [robust_z(np.where(D.r_proc_short > 0, 0.0, cV))], [robust_z(cA)]
    if os.path.exists(f'{CACHE}/induced_lexicon.pkl'):  # S2b: in-domain word2vec-induced lexicon (valence only)
        from score_induced import feats as induced_feats
        w2v_v = pd.Series([induced_feats(t, s)[0] for t, s in zip(df.clean_text, df.source)])
        zV.append(robust_z(w2v_v.fillna(w2v_v.median())))
    if not a.no_students and os.path.exists(f'{CACHE}/student_V.joblib'):
        import joblib
        hv, tfidf = joblib.load(f'{CACHE}/tfidf.joblib')
        X = tfidf.transform(hv.transform(('__src_' + df.source + ' ' + df.clean_text).values))
        zV.append(robust_z(joblib.load(f'{CACHE}/student_V.joblib').predict(X)))
        zA.append(robust_z(joblib.load(f'{CACHE}/student_A.joblib').predict(X)))
        zA.append(robust_z(joblib.load(f'{CACHE}/student_excl.joblib').predict_proba(X)[:, 1]))
    eV = np.where(D.r_proc_short > 0, 0.0, np.mean(zV, axis=0)); eA = np.mean(zA, axis=0)
    # procedural lines and bare verdicts are the calmest utterances: pin their arousal low (10th percentile)
    eA = np.where((D.r_proc_short > 0) | (D.r_verdict > 0), np.quantile(eA, 0.10), eA)
    eb = pd.read_csv(EMOBANK)
    out = pd.DataFrame({'id': df.id, 'valence_chunks_weighted_mean': calibrate(eV, 'V', eb),
                        'arousal_chunks_weighted_mean': calibrate(eA, 'A', eb)})
    out.to_csv(a.out_csv, index=False)
    print('wrote', a.out_csv, out.shape, out.describe().round(3).to_dict())


if __name__ == '__main__':
    main()
