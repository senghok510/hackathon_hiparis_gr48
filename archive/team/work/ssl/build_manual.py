"""Feature table for the 622 rows of ../manual_V_A_annotation.csv (train rows; labels on their own 0-1 scale with
0.1 steps, NOT on the hidden-test moments). Same columns as data/eval_rows.parquet (build_eval.py) plus every
pretext output (saved LightGBM pretext models applied to these rows). Output: data/manual_rows.parquet
(part='manual', V/A = the manual labels as given) and data/pretext_preds_manual.parquet.
Note: these rows were NOT held out of the label-free (self-supervised) training of the pretext / tabular / token
models; check_manual_shift() in manual_eval.py measures whether that matters."""
import sys
W = '/home/nucrow/W/HiParis/Hickathon/work'
sys.path.insert(0, W)
import os
import numpy as np, pandas as pd, lightgbm as lgb
from lexfeat import rule_features
import v2

D = f'{W}/ssl/data'
MODEL = lambda k: next(p for p in (f'{W}/ssl/models/pretext_{k}.txt', f'{D}/pretext_{k}.txt') if os.path.exists(p))
lab = pd.read_csv(f'{W}/manual_V_A_annotation.csv').rename(columns={'valence': 'V', 'arousal': 'A'}).assign(part='manual')
ids = list(set(lab.id))
f = pd.read_parquet(f'{D}/train_feats.parquet', filters=[('id', 'in', ids)])
t = pd.read_parquet(f'{D}/train_text.parquet', filters=[('id', 'in', ids)])
lx = pd.read_parquet(f'{W}/cache/train_feats.parquet')
lx = lx[lx.id.isin(ids)][['id'] + [c for c in lx.columns if c.startswith('lx_') or c.startswith('U1_')]]
X = f.merge(t, on='id').merge(lx, on='id', how='left')
for fam in ('word', 'char'):
    X = X.merge(pd.read_parquet(f'{W}/cache/tfidf_svd/svd_{fam}.parquet', filters=[('id', 'in', ids)]), on='id', how='left')
df = lab.merge(X, on='id', how='inner')
assert len(df) == len(lab), (len(df), len(lab))
df['clean_text'] = df.clean_text.fillna('')
rf = rule_features(df); df[list(rf.columns)] = rf
A = v2.load()
df = v2.add_indicators(df, A)
sc = v2.Scorer(A).raw_scores(df)
df['v2_V'], df['v2_A'] = sc['V'], sc['A']
ev = pd.read_parquet(f'{D}/eval_rows.parquet', columns=None)
missing = [c for c in ev.columns if c not in df.columns and c not in ('part',)]
print('eval_rows columns missing here:', missing)
df.to_parquet(f'{D}/manual_rows.parquet')

# pretext outputs (same views as pretext.py)
cols = list(df.columns)
PUNCT = ('exclamation', 'question', 'punctuation', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash',
         'quotation', 'parenthesis', 'interruption', 'applause', 'laughter', 'bracket', 'quote_character', 'end_')
GLOVE = [c for c in cols if c.startswith('glove_mean_')]
TFW = [c for c in cols if c.startswith('tfidf_svd_')]
NRC = [c for c in cols if c.startswith('nrc_')]
CTX = [c for c in cols if c.startswith('ctx_') and not any(p in c for p in PUNCT)]
EN = [c for c in cols if c.startswith('en_') and not any(p in c for p in PUNCT)]
ENVIEW = GLOVE + TFW + NRC + CTX + EN
VIEWS = {'excl_fr_enview': ENVIEW, 'excl_fr_glove_tfw': GLOVE + TFW, 'excl_fr_glove': GLOVE, 'quest_all_enview': ENVIEW,
         'nrcV_mean_from_glove': GLOVE, 'nrcV_q10_from_glove': GLOVE, 'nrcA_mean_from_glove': GLOVE,
         'nrcA_q90_from_glove': GLOVE, 'nrcV_mean_from_glove_tfw': GLOVE + TFW, 'nrcA_q90_from_glove_tfw': GLOVE + TFW,
         'extneg_from_glove_tfw': GLOVE + TFW, 'negation_from_enview': [c for c in ENVIEW if 'negation' not in c],
         'quest_all_enview_notfw': [c for c in ENVIEW if c not in TFW], 'extneg_from_glove': GLOVE,
         'negation_from_enview_notfw': [c for c in ENVIEW if 'negation' not in c and c not in TFW],
         'interrupt_fr_enview': ENVIEW}
P = pd.DataFrame({'id': df.id.values})
for k, inp in VIEWS.items():
    m = lgb.Booster(model_file=MODEL(k))
    assert m.num_feature() == len(inp), (k, m.num_feature(), len(inp))
    P[k] = m.predict(df[inp].values)
# sanity: same pipeline reproduces the stored eval-row predictions
evp = pd.read_parquet(f'{D}/pretext_preds.parquet')
e = ev[ev.id.isin(evp.id)].head(300)
for k, inp in VIEWS.items():
    chk = lgb.Booster(model_file=MODEL(k)).predict(e[inp].values)
    ref = e[['id']].merge(evp, on='id')[k].values
    print('reproduce', k, np.abs(chk - ref).max())
P.to_parquet(f'{D}/pretext_preds_manual.parquet')
print(df.shape, P.shape, df.source.value_counts().to_dict())
