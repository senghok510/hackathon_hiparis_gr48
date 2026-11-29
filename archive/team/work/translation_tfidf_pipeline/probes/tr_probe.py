"""Fidelity probe: translate French texts several ways with Helsinki-NLP/opus-mt-fr-en (HF transformers)."""
import re, sys, time, torch, pandas as pd
from transformers import MarianMTModel, MarianTokenizer
M = 'Helsinki-NLP/opus-mt-fr-en'
tok = MarianTokenizer.from_pretrained(M); model = MarianMTModel.from_pretrained(M).cuda().eval()
print('gen config', model.generation_config, flush=True)
df = pd.read_parquet(sys.argv[1]); out = sys.argv[2]
SENT = re.compile(r'(?<=[.!?…])\s+')

def run(texts, bs=32, **gen):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])); res = [None] * len(texts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; batch = [texts[i] for i in idx]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, **gen)
        for i, t in zip(idx, tok.batch_decode(g, skip_special_tokens=True)):
            res[i] = t
    return res

texts = df.clean_text.fillna('').tolist()
R = {}
for mode, gen in [('whole_default', {}), ('whole_greedy', {'num_beams': 1})]:
    t = time.time(); R[mode] = run(texts, **gen); print(mode, time.time() - t, flush=True)
sents = [SENT.split(t) for t in texts]; flat = [s for ss in sents for s in ss]
for mode, gen in [('sent_default', {}), ('sent_greedy', {'num_beams': 1})]:
    t = time.time(); tr = run(flat, bs=64, **gen); it = iter(tr)
    R[mode] = [' '.join(next(it) for _ in ss) for ss in sents]; print(mode, time.time() - t, flush=True)
pd.DataFrame({'id': df.id, **R}).to_parquet(out)
