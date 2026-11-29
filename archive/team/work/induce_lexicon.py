"""S2b: induce domain lexicons from word vectors trained from scratch on the parliamentary corpus.

For each language group, word2vec is trained on the training texts; a ridge regression maps word
vectors to NRC VAD v2.1 scores (French words via the NRC French translations), and is then
extrapolated to every word in the vocabulary. Outputs {word: (valence, arousal)} per group.
"""
import sys, pickle, time
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from lexfeat import load_lexicons, tokenize, FR_SOURCES

TRAIN = '/home/nucrow/W/HiParis/Hickathon/Hi!ckathon-Challenge/x_train_final.csv'
CACHE = '/home/nucrow/W/HiParis/Hickathon/work/cache'

if __name__ == '__main__':
    t0 = time.time()
    df = pd.read_csv(TRAIN, usecols=['clean_text', 'source'], engine='pyarrow')
    df['clean_text'] = df.clean_text.fillna('')
    uni, mwe, fr = load_lexicons()
    df = df.drop_duplicates('clean_text')
    out = {}
    for grp, srcs in (('fr', FR_SOURCES), ('en', {'uk_commons', 'us_congress'})):
        sub = df[df.source.isin(srcs)].drop_duplicates('clean_text')
        corpus = f'{CACHE}/corpus_{grp}.txt'
        with open(corpus, 'w') as fh:
            for t, s in zip(sub.clean_text, sub.source):
                toks = tokenize(t, s)
                if len(toks) > 2:
                    fh.write(' '.join(toks) + '\n')
        del sub
        w2v = Word2Vec(corpus_file=corpus, vector_size=200, window=8, min_count=5, sg=1, negative=10, epochs=5, workers=8, seed=2026)
        w2v.save(f'{CACHE}/w2v_{grp}.model')
        lex = fr if grp == 'fr' else uni
        words = [w for w in lex if w in w2v.wv.key_to_index]
        X = np.vstack([w2v.wv[w] for w in words])
        res = {}
        for j, k in enumerate(('valence', 'arousal')):
            y = np.array([lex[w][j] for w in words])
            m = RidgeCV(alphas=np.logspace(-1, 3, 9))
            p = cross_val_predict(m, X, y, cv=5)
            print(f'{grp} {k}: {len(words)} seed words, word-level CV r={np.corrcoef(p, y)[0,1]:.3f}', flush=True)
            m.fit(X, y); res[k] = m
        vocab = list(w2v.wv.key_to_index)
        V = np.vstack([w2v.wv[w] for w in vocab])
        pv, pa = res['valence'].predict(V), res['arousal'].predict(V)
        # keep human scores where they exist; induced scores elsewhere
        out[grp] = {w: (lex[w] if w in lex else (float(a), float(b))) for w, a, b in zip(vocab, pv, pa)}
        print(grp, 'vocab', len(vocab), f'{time.time()-t0:.0f}s', flush=True)
    pickle.dump(out, open(f'{CACHE}/induced_lexicon.pkl', 'wb'))
