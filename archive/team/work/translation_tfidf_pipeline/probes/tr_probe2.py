"""Chunking probe: pack sentences greedily into chunks up to a word or token budget, translate each chunk (HF, default beams)."""
import re, sys, time, torch, pandas as pd
from transformers import MarianMTModel, MarianTokenizer
M = 'Helsinki-NLP/opus-mt-fr-en'
tok = MarianTokenizer.from_pretrained(M); model = MarianMTModel.from_pretrained(M).cuda().eval()
df = pd.read_parquet(sys.argv[1]); out = sys.argv[2]
SENT = re.compile(r'(?<=[.!?…])\s+')
def ntok(s): return len(tok(s).input_ids)
def pack(text, budget, unit):
    sents = [s for s in SENT.split(text) if s]; out, cur, n = [], [], 0
    for s in sents:
        k = len(s.split()) if unit == 'w' else ntok(s)
        if cur and n + k > budget:
            out.append(' '.join(cur)); cur, n = [], 0
        cur.append(s); n += k
    if cur: out.append(' '.join(cur))
    return out
def run(texts, bs=32):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])); res = [None] * len(texts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda')
        with torch.no_grad(): g = model.generate(**enc)
        for i, t in zip(idx, tok.batch_decode(g, skip_special_tokens=True)): res[i] = t
    return res
texts = df.clean_text.fillna('').tolist(); R = {}
for unit, budgets in (('w', (60, 80, 100, 128, 150, 200)), ('t', (128, 200, 256, 384))):
    for b in budgets:
        ch = [pack(t, b, unit) for t in texts]; flat = [c for cs in ch for c in cs]
        tr = iter(run(flat)); R[f'{unit}{b}'] = [' '.join(next(tr) for _ in cs) for cs in ch]; print(unit, b, flush=True)
pd.DataFrame({'id': df.id, **R}).to_parquet(out)
