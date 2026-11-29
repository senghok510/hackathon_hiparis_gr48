"""Check the full translation against the organizers' own English-text features on sample_x_test.csv.

Recomputes en_word_bigram_repetition and en_pronoun_i_density from our text_en and reports the share of French
rows where they match the provided values exactly, by text length.
Usage: python verify_translation.py <sample_x_test.csv> <text_en_french_rows.parquet>
"""
import re, sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1])
t = pd.read_parquet(sys.argv[2])
d = d[d.source.isin(['assemblee', 'senat'])].merge(t[['id', 'text_en']], on='id')
W = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*")  # reproduces the organizers' English word tokenizer


def bigram_rep(ws):
    if len(ws) < 3:
        return 0.0
    p = list(zip(ws, ws[1:]))
    return (len(p) - len(set(p))) / len(p)


ws = [[w.casefold() for w in W.findall(x)] for x in d.text_en]
d['ok'] = np.isclose([bigram_rep(w) for w in ws], d.en_word_bigram_repetition, atol=1e-6)
d['ok_i'] = np.isclose([sum(x in {'i', 'me', 'my', 'myself'} for x in w) / max(len(w), 1) for w in ws],
                       d.en_pronoun_i_density, atol=1e-6)
nw = d.clean_text.fillna('').str.split().str.len()
print('French rows', len(d), '| bigram exact %.3f | pronoun_i exact %.3f' % (d.ok.mean(), d.ok_i.mean()))
print(d.groupby(pd.cut(nw, [0, 8, 20, 50, 100, 200, 500])).ok.agg(['mean', 'size']).round(3).to_string())
