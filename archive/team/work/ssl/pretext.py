"""Category 1: turn provided features into prediction goals (no proxy labels anywhere in training).

Each task = (target column, input view, training rows). The target's own family is removed from the input, so the
model must infer it from the other evidence. Models are trained on TRAIN rows minus the 15k proxy pool rows
(deduplicated by text), then applied to the eval rows. Output: data/pretext_preds.parquet (id + one column per task).
"""
import sys, time
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd, lightgbm as lgb
from evalkit import D

t0 = time.time()
ev = pd.read_parquet(f'{D}/eval_rows.parquet')
tr = pd.read_parquet(f'{D}/train_feats.parquet')
txt = pd.read_parquet(f'{D}/train_text.parquet')
tr['h'] = pd.util.hash_pandas_object(txt.clean_text.fillna('') + '|' + tr.source, index=False).values
tf = pd.read_parquet('/home/nucrow/W/HiParis/Hickathon/work/cache/tfidf_svd/svd_word.parquet',
                     filters=[('id', '<', 869896)])
tr = tr.merge(tf, on='id', how='left')
tr = tr[~tr.id.isin(set(ev.id))].drop_duplicates('h').reset_index(drop=True)
print('train rows (dedup, minus pool):', len(tr), f'{time.time()-t0:.0f}s', flush=True)

cols = [c for c in tr.columns if c not in ('id', 'source', 'date', 'h')]
PUNCT = ('exclamation', 'question', 'punctuation', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash',
         'quotation', 'parenthesis', 'interruption', 'applause', 'laughter', 'bracket', 'quote_character', 'end_')
GLOVE = [c for c in cols if c.startswith('glove_mean_')]
TFW = [c for c in cols if c.startswith('tfidf_svd_')]
NRC = [c for c in cols if c.startswith('nrc_')]
CTX = [c for c in cols if c.startswith('ctx_') and not any(p in c for p in PUNCT)]
EN = [c for c in cols if c.startswith('en_') and not any(p in c for p in PUNCT)]
# "English view": everything computed on text_en without punctuation -> comparable across the four parliaments
ENVIEW = GLOVE + TFW + NRC + CTX + EN
FR = tr.source.isin(['assemblee', 'senat']).values

TASKS = {
    # name: (target, inputs, row mask, objective)
    'excl_fr_enview': ('native_exclamation_sentence_fraction', ENVIEW, FR, 'cross_entropy'),
    'excl_fr_glove_tfw': ('native_exclamation_sentence_fraction', GLOVE + TFW, FR, 'cross_entropy'),
    'excl_fr_glove': ('native_exclamation_sentence_fraction', GLOVE, FR, 'cross_entropy'),
    'quest_all_enview': ('native_question_sentence_fraction', ENVIEW, None, 'cross_entropy'),
    'nrcV_mean_from_glove': ('nrc_V_mean', GLOVE, None, 'regression'),
    'nrcV_q10_from_glove': ('nrc_V_q10', GLOVE, None, 'regression'),
    'nrcA_mean_from_glove': ('nrc_A_mean', GLOVE, None, 'regression'),
    'nrcA_q90_from_glove': ('nrc_A_q90', GLOVE, None, 'regression'),
    'nrcV_mean_from_glove_tfw': ('nrc_V_mean', GLOVE + TFW, None, 'regression'),
    'nrcA_q90_from_glove_tfw': ('nrc_A_q90', GLOVE + TFW, None, 'regression'),
    'extneg_from_glove_tfw': ('ctx_extreme_negative_fraction', GLOVE + TFW, None, 'regression'),
    'negation_from_enview': ('native_negations_density', [c for c in ENVIEW if 'negation' not in c], None, 'regression'),
    # translation-free variants: no rebuilt word TF-IDF (which used our own opus-mt run for French rows)
    'quest_all_enview_notfw': ('native_question_sentence_fraction', [c for c in ENVIEW if c not in TFW], None, 'cross_entropy'),
    'extneg_from_glove': ('ctx_extreme_negative_fraction', GLOVE, None, 'regression'),
    'negation_from_enview_notfw': ('native_negations_density', [c for c in ENVIEW if 'negation' not in c and c not in TFW], None, 'regression'),
    'interrupt_fr_enview': ('interruption_cue_present', ENVIEW, FR, 'cross_entropy'),
}
only = sys.argv[1:] or list(TASKS)
out = pd.DataFrame({'id': ev.id.values})
for name in only:
    tgt, inp, mask, obj = TASKS[name]
    d = tr if mask is None else tr[mask]
    y = d[tgt].values.astype(float)
    ok = np.isfinite(y)
    if obj == 'cross_entropy':
        y = np.clip(y, 0, 1)
    X = d[inp].values[ok]; y = y[ok]
    n = min(len(y), 400_000)
    idx = np.random.default_rng(0).permutation(len(y))[:n]
    va, trn = idx[: n // 20], idx[n // 20:]
    m = lgb.train(dict(objective=obj, learning_rate=0.05, num_leaves=127, min_data_in_leaf=50, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=12),
                  lgb.Dataset(X[trn], y[trn]), 1500, valid_sets=[lgb.Dataset(X[va], y[va])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    p_va = m.predict(X[va])
    r = np.corrcoef(p_va, y[va])[0, 1]
    out[name] = m.predict(ev[inp].values)
    print(f'{name:28s} n={n} iters={m.best_iteration} heldout pretext r={r:.3f} ({time.time()-t0:.0f}s)', flush=True)
    m.save_model(f'{D}/pretext_{name}.txt')
prev = f'{D}/pretext_preds.parquet'
try:
    old = pd.read_parquet(prev); old = old.drop(columns=[c for c in out.columns if c != 'id' and c in old])
    out = old.merge(out, on='id')
except FileNotFoundError:
    pass
out.to_parquet(prev)
