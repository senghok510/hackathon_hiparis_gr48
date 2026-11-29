"""Extract representations + zero-shot pretext outputs from a trained token transformer, for the eval rows
(or all rows with --all). Inference keeps sentence-final punctuation hidden ([EOS_P]), exactly as in training.
Per row (windows of 255 tokens, aggregated by token count):
  tm_*  mean-pooled final hidden state; tc_* [CLS] state
  tok_pexcl / tok_pq / tok_pell : mean predicted P('!'), P('?'), P('...') over hidden sentence ends
  tok_cV / tok_cA / tok_cD      : context-only NRC prediction, averaged over all word positions; every word is
                                  masked exactly once across 7 passes, so the value comes from its context only
"""
import sys, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.argv, rest = sys.argv[:1], sys.argv[1:]
ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='base'); ap.add_argument('--all', action='store_true'); ap.add_argument('--ids', default=None); ap.add_argument('--ckpt', default=None); ap.add_argument('--device', default=None)
a = ap.parse_args(rest)
ap2 = None
import glob
ck = torch.load(a.ckpt or [p for p in glob.glob(f'/workspace/hick/tok*/ckpt_{a.tag}.pt')][0], map_location='cpu')
sys.argv = ['x'] + sum([[f'--{k}', str(v)] for k, v in ck['args'].items()], []) + (['--device', a.device] if a.device else [])
import train_tok as T
model = T.Model(T.args.d, T.args.layers, T.args.heads).to(T.dev); model.load_state_dict(ck['model'], strict=False); model.eval()
meta = T.meta
if a.ids:
    sel = np.flatnonzero(meta.id.isin(set(pd.read_parquet(a.ids).id)).values & meta.dup_first.values | meta.id.isin(set(pd.read_parquet(a.ids).id)).values)
else:
    sel = np.flatnonzero(meta.split.values == 'test') if a.all else np.flatnonzero(meta.id.isin(T.evid).values)
off = T.off; L = T.L
tok = T.tok_all
res = {k: [] for k in ('tm', 'tc', 'pexcl', 'pq', 'pell', 'neos', 'cV', 'cA', 'cD', 'nw')}
B = 256
wins = []   # (row_k, start, length)
for k, r in enumerate(sel):
    ln = off[r + 1] - off[r]
    for s in range(0, max(ln, 1), L):
        wins.append((k, off[r] + s, max(0, min(L, ln - s))))
wins = np.array(wins)
acc = {key: np.zeros((len(sel),) + sh, np.float64) for key, sh in
       (('tm', (T.args.d,)), ('tc', (T.args.d,)), ('w', ()), ('pexcl', ()), ('pq', ()), ('pell', ()), ('neos', ()),
        ('cV', ()), ('cA', ()), ('cD', ()), ('nw', ()))}
ar = torch.arange(L, device=T.dev)[None]
with torch.no_grad(), T.AMP():
    for i in range(0, len(wins), B):
        w = torch.from_numpy(wins[i:i + B]).to(T.dev)
        valid = ar < w[:, 2:3]
        t = torch.where(valid, tok[(w[:, 1:2] + ar).clamp(max=len(tok) - 1)].long(), torch.zeros_like(ar))
        t = torch.cat([torch.full((len(w), 1), T.CLS, device=T.dev, dtype=torch.long), t], 1)
        eos = (t == T.P_DOT) | (t == T.P_EXCL) | (t == T.P_Q) | (t == T.P_ELL)
        x = torch.where(eos, torch.full_like(t, T.EOSP), t)
        h = model(x).float()
        m = (x != T.PAD).float()
        tm = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        pp = F.softmax(model.punct(h).float(), -1); pq = torch.sigmoid(model.quest(h).float()).squeeze(-1)
        e = eos.float()
        word = ((t >= T.FIRST_WORD) | (t == T.NUM) | (t == T.UNK)).float()
        cv = torch.zeros(t.shape + (3,), device=T.dev)
        grp = torch.arange(t.shape[1], device=T.dev)[None].expand_as(t) % 7
        for g in range(7):
            mg = (grp == g) & (word > 0)
            hg = model(torch.where(mg, torch.full_like(x, T.MASK), x)).float()
            cv += model.nrc(hg).float() * mg[..., None].float()
        k = w[:, 0].cpu().numpy(); wt = w[:, 2].float().clamp(min=1)
        def add(key, val): np.add.at(acc[key], k, val.double().cpu().numpy())
        add('tm', tm * wt[:, None]); add('tc', h[:, 0] * wt[:, None]); add('w', wt)
        add('pexcl', (pp[..., 1] * e).sum(1)); add('pell', (pp[..., 3] * e).sum(1)); add('pq', (pq * e).sum(1))
        add('neos', e.sum(1)); add('nw', word.sum(1))
        for j, key in enumerate(('cV', 'cA', 'cD')): add(key, (cv[..., j] * word).sum(1))
out = {'id': meta.id.values[sel]}
W = acc['w'][:, None]
for j in range(T.args.d):
    out[f'tm_{j}'] = acc['tm'][:, j] / W[:, 0]; out[f'tc_{j}'] = acc['tc'][:, j] / W[:, 0]
ne = np.maximum(acc['neos'], 1); nw = np.maximum(acc['nw'], 1)
out.update(tok_pexcl=acc['pexcl'] / ne, tok_pq=acc['pq'] / ne, tok_pell=acc['pell'] / ne,
           tok_cV=acc['cV'] / nw, tok_cA=acc['cA'] / nw, tok_cD=acc['cD'] / nw,
           tok_pexcl_sum=acc['pexcl'], tok_neos=acc['neos'])
pd.DataFrame(out).to_parquet(f'{T.T}/tokfeat_{a.tag}{"_all" if a.all else ""}{"_ids" if a.ids else ""}.parquet')
print('wrote', len(sel), 'rows')
