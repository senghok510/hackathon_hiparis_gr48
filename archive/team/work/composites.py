"""Label-free composites ("improper linear models"): unit-weighted averages of standardized
indicators whose sign is fixed a priori, plus a first-principal-component variant."""
import numpy as np
import pandas as pd

# indicator -> a-priori sign (no labels used to choose these)
VAL_SIGNS = {
    'nrc_V_mean': +1, 'nrc_V_q10': +1, 'ctx_extreme_negative_fraction': -1, 'ctx_extreme_positive_fraction': +1,
    'lx_v_neg': +1, 'lx_v_polar': +1, 'lx_neg': -1, 'lx_pos': +1,
    'en_negative_frame_density': -1, 'en_positive_frame_density': +1, 'en_thanks_density': +1,
    'en_confrontation_density': -1, 'en_cooperation_density': +1, 'native_negations_density': -1,
}
ARO_SIGNS = {
    'r_proc_density': -1, 'r_proc_short': -1, 'r_verdict': -1, 'r_excl': +1, 'native_exclamation_sentence_fraction': +1,
    'lx_a_polar': +1, 'lx_hiA': +1, 'lx_absv': +1, 'lx_neg': +1, 'nrc_A_mean': +1,
    'ctx_high_arousal_fraction': +1, 'ctx_negative_high_arousal_fraction': +1, 'en_intensifier_density': +1,
    'en_confrontation_density': +1, 'ctx_lexical_emotional_magnitude_mean': +1,
}


def robust_z(x, groups=None):
    """Rank-based normal scores (optionally within groups); robust to heavy tails and lexicon scale."""
    from scipy.special import ndtri
    def rz(s):
        r = (s.rank(method='average') - 0.5) / s.notna().sum()
        return pd.Series(ndtri(r.clip(1e-6, 1 - 1e-6).values), index=s.index)
    x = pd.Series(x)
    if groups is None:
        return rz(x)
    return x.groupby(groups).transform(rz)


def composite(df, signs, groups=None, reliability=None):
    Z = pd.DataFrame({c: s * robust_z(df[c], groups) for c, s in signs.items() if c in df})
    out = Z.mean(axis=1, skipna=True).fillna(0)
    if reliability is not None:
        out = out * reliability
    return out, Z


def first_pc(Z, anchor):
    Zf = Z.fillna(0).values
    Zf = (Zf - Zf.mean(0)) / (Zf.std(0) + 1e-9)
    _, _, vt = np.linalg.svd(Zf, full_matrices=False)
    pc = Zf @ vt[0]
    if np.corrcoef(pc, Z[anchor].fillna(0))[0, 1] < 0:
        pc = -pc
    return pd.Series(pc, index=Z.index), pd.Series(vt[0], index=Z.columns)
