"""Lexicon-masked distant supervision: SIF-300 mean over tokens NOT in NRC -> predict NRC stats (B family) of the text.
The learned mapping must infer affect from context words only; predictions are complementary to the lexicon itself."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
from toklib import *
L = letter_mask(); voc = vocab()
nrc_idx = np.load(f'{ROOT}/feat/nrc_vocab_idx.npy')
innrc = np.zeros(len(voc), bool); innrc[nrc_idx] = True
cnt = np.load(f'{ROOT}/feat/vocab_counts.npy'); p = cnt / cnt.sum()
S, ws = segment_mean(glove(300), w=1e-3 / (1e-3 + p), keep=L & ~innrc)
np.save(f'{ROOT}/feat/sif300_nonlex.npy', S.astype(np.float16))
print('nonlex sif saved; rows with no non-lex tokens', (ws == 0).mean())
