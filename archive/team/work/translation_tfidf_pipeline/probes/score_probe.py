"""Which translation setup reproduces the organizers' text_en? Compare features recomputed on our translations."""
import re, sys, numpy as np, pandas as pd
rows = pd.read_parquet(sys.argv[1]); tr = pd.read_parquet(sys.argv[2]); d = rows.merge(tr, on='id')
W = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*")
CUES = {'en_pronoun_i_density': {'i', 'me', 'my', 'myself'}, 'en_pronoun_we_density': {'we', 'us', 'our', 'ours', 'ourselves'},
        'en_pronoun_you_density': {'you', 'your', 'yours', 'yourself', 'yourselves'}}
def bigram_rep(ws):
    if len(ws) < 3: return 0.0
    p = list(zip(ws, ws[1:])); return (len(p) - len(set(p))) / len(p)
for mode in [c for c in tr.columns if c != 'id']:
    ws = [[w.casefold() for w in W.findall(t)] for t in d[mode]]
    res = {'bigram_rep': np.mean(np.isclose([bigram_rep(w) for w in ws], d.en_word_bigram_repetition, atol=1e-6))}
    for f, cue in CUES.items():
        res[f] = np.mean(np.isclose([sum(x in cue for x in w) / max(len(w), 1) for w in ws], d[f], atol=1e-6))
    q = d[mode].str.count(r'\?') > 0
    print(f'{mode:15s}', ' '.join(f'{k}={v:.3f}' for k, v in res.items()))
