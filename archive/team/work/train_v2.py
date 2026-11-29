"""Train the v2 label-free pipeline. No labels are used anywhere in this script.

  1. Family-balanced teacher composites (family.py) fitted on all TRAIN rows from the provided indicators plus our
     lexicon/rule features (cache/train_feats.parquet).
  2. Native TF-IDF + SVD per language on TRAIN clean_text (no translation model). The "procedure vs argued speech"
     component is picked without labels, as the one most aligned with our procedural-formula density r_proc_density.
  3. TF-IDF students on DEDUPLICATED train texts: ridge on each teacher (V, A) and a logistic "!"-predictor.
     Excluded from student training: texts of the proxy-labelled validation rows (so evaluation stays held-out) and a
     4% random calibration hold-out of train rows (so student score distributions are measured out of sample).
  4. Saves the hold-out rows with every indicator, so predict.py can fit the final composites on them.

Artefacts go to cache/v2/. Usage: python train_v2.py
"""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, LogisticRegression
from composites import VAL_SIGNS, ARO_SIGNS
from lexfeat import rule_features
from family import FamilyComposite, RefRank

DATA = f'{HERE}/../Hi!ckathon-Challenge'
CACHE = f'{HERE}/cache'
SMOKE = int(os.environ.get('SMOKE', '0'))           # SMOKE=60000 runs everything on a subsample
OUT = f'{CACHE}/v2' + ('_smoke' if SMOKE else '')
LANG = {'assemblee': 'fr', 'senat': 'fr', 'uk_commons': 'en', 'us_congress': 'en'}
PROVIDED = sorted(c for c in set(VAL_SIGNS) | set(ARO_SIGNS) if not c.startswith(('lx_', 'r_')))
HOLDOUT_FRAC, SEED = 0.04, 2026
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def text_with_source(df):
    return ('__src_' + df.source + ' ' + df.clean_text).values


def fit_native_tfidf(D):
    """Per-language word TF-IDF (1-2 grams) + 32-D SVD on unique train texts; returns {lang: (vec, svd, comp, sign)}."""
    models = {}
    for lang in ('fr', 'en'):
        d = D[D.lang == lang]
        uniq = d.clean_text.drop_duplicates()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, max_df=0.98, lowercase=True,
                              sublinear_tf=True, dtype=np.float32)
        X = vec.fit_transform(uniq.values)
        svd = TruncatedSVD(32, n_iter=5, random_state=SEED).fit(X)
        sub = d.sample(20000, random_state=0)
        Q = svd.transform(vec.transform(sub.clean_text.values))
        align = np.array([spearmanr(Q[:, j], sub.r_proc_density.values)[0] for j in range(Q.shape[1])])
        j = int(np.argmax(np.abs(align)))
        sign = -float(np.sign(align[j]))      # orient so that + = argued speech, - = chair procedure
        models[lang] = (vec, svd, j, sign)
        terms = np.array(vec.get_feature_names_out()); c = svd.components_[j] * sign
        log(f'native tfidf {lang}: {len(uniq)} unique texts, component {j} (rho with r_proc_density {align[j]:+.3f})',
            '| + end:', list(terms[np.argsort(-c)[:8]]), '| - end:', list(terms[np.argsort(c)[:8]]))
    return models


def native_proc(df, models):
    """Raw oriented procedure component; each language on its own scale (aligned later in nproc_features)."""
    out = np.full(len(df), np.nan)
    lang = df.source.map(LANG).values
    for lg, (vec, svd, j, sign) in models.items():
        m = lang == lg
        if m.any():
            out[m] = sign * svd.transform(vec.transform(df.clean_text.values[m]))[:, j]
    return out


def fit_nproc_alignment(D, raw):
    """Two label-free versions of the component, comparable across languages:
       nproc_lang    = rank-normal within language (drops the between-language level);
       nproc_aligned = that score moved to the language's mean/sd of -rank_normal(r_proc_density) pooled over all
                       languages (imports the between-language level from the regex, keeps the SVD's ranking)."""
    lang = D.source.map(LANG).values
    rp = RefRank().fit(D.r_proc_density.values)
    zp = -rp.transform(D.r_proc_density.values)
    al = {'proc_ref': rp}
    for lg in ('fr', 'en'):
        m = lang == lg
        al[lg] = (RefRank().fit(raw[m]), float(np.nanmean(zp[m])), float(np.nanstd(zp[m])))
    return al


def nproc_features(df, raw, al):
    lang = df.source.map(LANG).values
    z = np.full(len(df), np.nan); za = np.full(len(df), np.nan)
    for lg in ('fr', 'en'):
        m = lang == lg
        rr, mu, sd = al[lg]
        z[m] = rr.transform(raw[m]); za[m] = mu + sd * z[m]
    return z, za


def fit_student(kind, X, y):
    if kind == 'ridge':
        return Ridge(alpha=0.3, solver='sparse_cg', max_iter=200, tol=1e-4).fit(X, y)
    return LogisticRegression(C=4.0, max_iter=300).fit(X, y)


def main():
    os.makedirs(OUT, exist_ok=True)
    D = pd.read_csv(f'{DATA}/x_train_final.csv', usecols=['id', 'source', 'clean_text'] + PROVIDED, engine='pyarrow')
    D['clean_text'] = D.clean_text.fillna('')
    D = D.merge(pd.read_parquet(f'{CACHE}/train_feats.parquet').drop(columns=['source', 'U1_V', 'U1_A']), on='id')
    if SMOKE:
        D = D.sample(SMOKE, random_state=0).reset_index(drop=True)
    rf = rule_features(D)          # cached train_feats predate r_verdict; the regex rules are cheap to redo
    D[list(rf.columns)] = rf
    D['lang'] = D.source.map(LANG)
    log('train rows', len(D))

    # 1. teachers (label-free), fitted on all train rows
    teach = {k: FamilyComposite(s).fit(D) for k, s in (('V', VAL_SIGNS), ('A', ARO_SIGNS))}
    for k in teach:
        D[f'teach_{k}'] = teach[k].transform(D).astype(np.float32)
        log(f'teacher {k} families', {f: len(c) for f, c in teach[k].groups.items()})
    joblib.dump(teach, f'{OUT}/teachers.joblib')

    # 2. native TF-IDF procedure component
    nat = fit_native_tfidf(D)
    joblib.dump(nat, f'{OUT}/native_tfidf.joblib')
    for lg, (vec, svd, j, sign) in nat.items():   # keep the plain dictionaries too
        pd.DataFrame({'col': np.arange(len(vec.vocabulary_)), 'term': vec.get_feature_names_out(), 'idf': vec.idf_}) \
            .to_parquet(f'{OUT}/native_tfidf_{lg}_vocab.parquet')
        np.savez(f'{OUT}/native_tfidf_{lg}_svd.npz', components=svd.components_, chosen=j, sign=sign,
                 explained_variance_ratio=svd.explained_variance_ratio_)
    sample = D.sample(min(200_000, len(D)), random_state=1).reset_index(drop=True)
    al = fit_nproc_alignment(sample, native_proc(sample, nat))
    joblib.dump(al, f'{OUT}/nproc_alignment.joblib')
    log('native component alignment', {lg: (round(al[lg][1], 3), round(al[lg][2], 3)) for lg in ('fr', 'en')})

    # 3. students on deduplicated texts, excluding labelled-validation texts and the calibration hold-out
    lab = set()
    for f in ('val10k_feats.parquet', 'val5k_feats.parquet', 'val.parquet'):
        lab |= set(pd.read_parquet(f'{HERE}/validation/{f}', columns=['clean_text']).clean_text.fillna(''))
    hold = np.random.default_rng(SEED).random(len(D)) < HOLDOUT_FRAC
    banned = lab | set(D.clean_text.values[hold])
    T = D[~D.clean_text.isin(banned)].drop_duplicates(['source', 'clean_text']).reset_index(drop=True)
    log(f'student training texts: {len(T)} unique (hold-out rows {hold.sum()}, labelled texts excluded {len(lab)})')
    hv = HashingVectorizer(n_features=2 ** 21, ngram_range=(1, 2), alternate_sign=False, norm=None, lowercase=True)
    tfidf = TfidfTransformer(sublinear_tf=True)
    X = tfidf.fit_transform(hv.transform(text_with_source(T))).astype(np.float32)
    excl = T.clean_text.str.contains('!').astype(int).values
    log('student tfidf', X.shape)
    jobs = [('stu_V', 'ridge', T.teach_V.values), ('stu_A', 'ridge', T.teach_A.values), ('s6_excl', 'logit', excl)]
    fitted = Parallel(n_jobs=3, backend='loky')(delayed(fit_student)(kind, X, y) for _, kind, y in jobs)
    students = {name: m for (name, _, _), m in zip(jobs, fitted)}
    joblib.dump({'hv': hv, 'tfidf': tfidf, **students}, f'{OUT}/students.joblib')
    log('students done')

    # 4. hold-out rows with every indicator (for fitting the final composites out of sample)
    H = D[hold].reset_index(drop=True)
    from score_induced import feats as induced_feats
    H['w2v_V'] = [induced_feats(t, s)[0] for t, s in zip(H.clean_text, H.source)]
    Xh = tfidf.transform(hv.transform(text_with_source(H)))
    H['stu_V'] = students['stu_V'].predict(Xh); H['stu_A'] = students['stu_A'].predict(Xh)
    H['s6_excl'] = students['s6_excl'].predict_proba(Xh)[:, 1]
    H['nproc_raw'] = native_proc(H, nat)
    H['nproc_lang'], H['nproc_aligned'] = nproc_features(H, H.nproc_raw.values, al)
    for k in ('V', 'A'):
        log(f'hold-out fidelity student {k} vs teacher: r={np.corrcoef(H[f"stu_{k}"], H[f"teach_{k}"])[0, 1]:.3f}')
    H.drop(columns=['clean_text']).to_parquet(f'{OUT}/holdout.parquet')
    log('saved', OUT)


if __name__ == '__main__':
    main()
