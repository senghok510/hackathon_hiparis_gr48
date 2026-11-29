"""Translate unique French texts with Helsinki-NLP/opus-mt-fr-en through CTranslate2 on the GPU.

Chunking reproduces what matches the organizers' text_en best: sentences (split after . ! ? …) are packed
greedily into chunks of at most BUDGET Marian tokens (incl. </s>); each chunk is translated with beam 4
(the model's default generation config) and the chunk translations are joined with spaces.
Resumable: unique chunks are translated in shards written to <out_dir>/shard_XXXX.parquet.
Usage: python tr_full_ct2.py <in.parquet with column text> <out_dir> <compute_type> [budget=256] [limit]
"""
import os, re, sys, time
import pandas as pd, ctranslate2
from transformers import MarianTokenizer

M = 'Helsinki-NLP/opus-mt-fr-en'; CT2 = '/workspace/hick/opus_ct2'
src, out_dir, ctype = sys.argv[1], sys.argv[2], sys.argv[3]
BUDGET = int(sys.argv[4]) if len(sys.argv) > 4 else 256
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
os.makedirs(out_dir, exist_ok=True)
tok = MarianTokenizer.from_pretrained(M)
tr = ctranslate2.Translator(CT2, device='cuda', compute_type=ctype)
SENT = re.compile(r'(?<=[.!?…])\s+')


def pack(text):
    sents = [s for s in SENT.split(text) if s]
    if not sents:
        return [text]
    out, cur, n = [], [], 0
    for s in sents:
        k = len(tok(s).input_ids)
        if cur and n + k > BUDGET:
            out.append(' '.join(cur)); cur, n = [], 0
        cur.append(s); n += k
    out.append(' '.join(cur))
    return out


df = pd.read_parquet(src)
texts = df.text.fillna('').tolist()
if limit:
    texts = texts[:limit]
t0 = time.time()
chunks = [pack(t) for t in texts]
units = sorted({c for cs in chunks for c in cs}, key=len)
print('texts', len(texts), 'unique chunks', len(units), f'pack {time.time()-t0:.0f}s', flush=True)
SHARD = 40000
for si in range(0, len(units), SHARD):
    path = f'{out_dir}/shard_{si // SHARD:04d}.parquet'
    if os.path.exists(path):
        continue
    part = units[si:si + SHARD]
    toks = [tok.convert_ids_to_tokens(tok(u, truncation=True, max_length=512).input_ids) for u in part]
    res = tr.translate_batch(toks, beam_size=4, max_batch_size=8192, batch_type='tokens', max_decoding_length=512)
    outs = [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True) for r in res]
    pd.DataFrame({'src': part, 'en': outs}).to_parquet(path)
    done = si + len(part)
    print(f'{done}/{len(units)} {time.time()-t0:.0f}s eta {(time.time()-t0)/done*(len(units)-done)/60:.1f} min', flush=True)
lut = pd.concat([pd.read_parquet(f'{out_dir}/{f}') for f in sorted(os.listdir(out_dir)) if f.startswith('shard_')])
lut = dict(zip(lut.src, lut.en))
pd.DataFrame({'text': texts, 'text_en': [' '.join(lut[c] for c in cs) for cs in chunks]}).to_parquet(f'{out_dir}/translated.parquet')
print('done', len(texts), f'{time.time()-t0:.0f}s', flush=True)
