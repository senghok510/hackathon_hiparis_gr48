"""v2 label-free scorer: family-balanced composites over lexicon / rule / word-list families plus TF-IDF students,
the in-domain induced lexicon and a native (translation-free) TF-IDF procedure component.

Everything is fitted on TRAIN rows by train_v2.py (no labels). The final composites and the calibration reference
are fitted on the 4% calibration hold-out, which the students never saw. predict.py and the validation script share
this module so they score rows identically.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd, joblib
from composites import VAL_SIGNS, ARO_SIGNS
from family import FamilyComposite, RefRank
from train_v2 import native_proc, nproc_features, text_with_source

V2 = f'{HERE}/cache/v2'

# Chosen on the 15k proxy rows among a handful of a-priori variants (see validation/results/v2_eval.txt).
CONFIG = {
    'V_extra': {'stu_V': +1, 'w2v_V': +1},
    'A_extra': {'stu_A': +1, 's6_excl': +1, 'nproc_aligned': +1},
    'V_proc_neutral': True,     # procedural lines ("La parole est à...", "I yield back") -> neutral valence
    'A_pin_calm': True,         # procedural lines and bare verdicts -> arousal pinned to the 10th percentile
}
# Label-free default output scale: the minimax-regret choice over the candidate target worlds (EmoBank-like,
# proxy-like, generic-rating-prompt-like, NRC-word-mean-like). It keeps >= 0.84 (V) and >= 0.66 (A) of the
# attainable CCC in every one of them. Override from the command line once the true scale is known.
DEFAULT_SCALE = {'V': (0.49, 0.12), 'A': (0.46, 0.15)}


def load():
    A = {'teachers': joblib.load(f'{V2}/teachers.joblib'), 'native': joblib.load(f'{V2}/native_tfidf.joblib'),
         'align': joblib.load(f'{V2}/nproc_alignment.joblib'), 'students': joblib.load(f'{V2}/students.joblib')}
    A['holdout'] = pd.read_parquet(f'{V2}/holdout.parquet')
    return A


def add_indicators(df, A, w2v=True):
    """df needs id, source, clean_text, the provided indicator columns and our lx_*/r_* features."""
    df = df.copy()
    df['clean_text'] = df.clean_text.fillna('')
    S = A['students']
    X = S['tfidf'].transform(S['hv'].transform(text_with_source(df)))
    df['stu_V'] = S['stu_V'].predict(X)
    df['stu_A'] = S['stu_A'].predict(X)
    df['s6_excl'] = S['s6_excl'].predict_proba(X)[:, 1]
    raw = native_proc(df, A['native'])
    df['nproc_lang'], df['nproc_aligned'] = nproc_features(df, raw, A['align'])
    if w2v and 'w2v_V' not in df:
        from score_induced import feats as induced_feats
        df['w2v_V'] = [induced_feats(t, s)[0] for t, s in zip(df.clean_text, df.source)]
    return df


class Scorer:
    def __init__(self, A, config=None):
        self.cfg = dict(CONFIG, **(config or {}))
        H = A['holdout']
        self.comp = {'V': FamilyComposite({**VAL_SIGNS, **self.cfg['V_extra']}).fit(H),
                     'A': FamilyComposite({**ARO_SIGNS, **self.cfg['A_extra']}).fit(H)}
        hs = self.raw_scores(H)
        self.ref = {k: RefRank().fit(hs[k]) for k in ('V', 'A')}   # train-row distribution of the final scores
        self.calm = np.quantile(self.ref['A'].ref, 0.10)

    def raw_scores(self, D):
        out = {k: self.comp[k].transform(D) for k in ('V', 'A')}
        proc = D.r_proc_short.values > 0
        if self.cfg['V_proc_neutral']:
            out['V'] = np.where(proc, 0.0, out['V'])
        if self.cfg['A_pin_calm'] and hasattr(self, 'calm'):
            out['A'] = np.where(proc | (D.r_verdict.values > 0), self.calm, out['A'])
        return out

    def predict(self, D, scale=None):
        """Scores -> train-referenced normal scores -> target scale (mean, sd), clipped to [0, 1]."""
        scale = dict(DEFAULT_SCALE, **(scale or {}))
        s = self.raw_scores(D)
        return {k: np.clip(scale[k][0] + scale[k][1] * self.ref[k].transform(s[k]), 0, 1) for k in ('V', 'A')}
