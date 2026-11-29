import re, numpy as np, pandas as pd
d = pd.read_csv('Hi!ckathon-Challenge/sample_x_test.csv')
d['clean_text'] = d.clean_text.fillna('')
CANDS = {'w+': r"\w+", "alpha'": r"[a-zA-Z']+", 'alpha': r"[A-Za-z]+", "w'": r"[\w']+", "b-w": r"\b[\w'-]+\b", "alpha'-": r"[A-Za-z][A-Za-z'\-]*",
         "uni'": r"[^\W\d_]+(?:'[^\W\d_]+)?", "uni": r"[^\W\d_]+", "uni'-": r"[^\W\d_]+(?:[-'][^\W\d_]+)*"}
def bigram_rep(ws):
    if len(ws) < 3: return 0.0
    pairs = list(zip(ws, ws[1:])); return (len(pairs) - len(set(pairs))) / len(pairs)
I = {'i', 'me', 'my', 'myself'}
for src in ['uk_commons', 'us_congress', 'assemblee']:
    g = d[d.source == src]
    for name, rx in CANDS.items():
        R = re.compile(rx)
        ws = [[w.casefold() for w in R.findall(t)] for t in g.clean_text]
        br = np.array([bigram_rep(w) for w in ws]); pi = np.array([sum(x in I for x in w) / max(len(w), 1) for w in ws])
        print(src, f'{name:7s}', 'bigram exact %.3f' % np.mean(np.isclose(br, g.en_word_bigram_repetition, atol=1e-6)),
              'pron_i exact %.3f' % np.mean(np.isclose(pi, g.en_pronoun_i_density, atol=1e-6)))
