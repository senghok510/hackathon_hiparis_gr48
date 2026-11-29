"""Compute every strategy's inputs for a proxy-labelled evaluation frame.

Adds: native lexicon (lx_*), rules (r_*), GloVe-50 projection (g50_*), in-domain word2vec lexicon (w2v_*),
TF-IDF students (stu_V, stu_A) and the "!"-predictor (s6_excl).

Usage: python build_eval_feats.py <labelled.parquet with id, source, clean_text + provided features> <out.parquet>
"""
import sys, pickle
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd, joblib
from lexfeat import LexScorer, rule_features
from score_induced import feats as induced_feats

CACHE = '/home/nucrow/W/HiParis/Hickathon/work/cache'
src, out = sys.argv[1:3]
D = pd.read_parquet(src).reset_index(drop=True)
D['clean_text'] = D.clean_text.fillna('')
L = LexScorer(pickle.load(open(f'{CACHE}/word_freq.pkl', 'rb')))
parts = [L.frame(D), rule_features(D)]
b = pickle.load(open(f'{CACHE}/glove50_beta.pkl', 'rb'))
G = D[[f'glove_mean_{i:02d}' for i in range(50)]].values.astype(float)
parts.append(pd.DataFrame({'g50_V': G @ b['valence'][0] + b['valence'][1], 'g50_A': G @ b['arousal'][0] + b['arousal'][1]}))
parts.append(pd.DataFrame([induced_feats(t, s) for t, s in zip(D.clean_text, D.source)], columns=['w2v_V', 'w2v_A', 'w2v_absV']))
hv, tfidf = joblib.load(f'{CACHE}/tfidf.joblib')
X = tfidf.transform(hv.transform(('__src_' + D.source + ' ' + D.clean_text).values))
parts.append(pd.DataFrame({'stu_V': joblib.load(f'{CACHE}/student_V.joblib').predict(X),
                           'stu_A': joblib.load(f'{CACHE}/student_A.joblib').predict(X),
                           's6_excl': joblib.load(f'{CACHE}/student_excl.joblib').predict_proba(X)[:, 1]}))
F = pd.concat(parts, axis=1)
F.index = D.index
pd.concat([D, F.drop(columns=[c for c in F.columns if c in D.columns])], axis=1).to_parquet(out)
print(out, D.shape, '+', F.shape[1], 'cols')
