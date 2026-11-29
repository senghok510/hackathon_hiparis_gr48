"""Token-level helpers: load token stream, vocab masks, GPU segment means."""
import numpy as np, torch, re
ROOT = '/workspace/va'
_C = {}
def load_tok():
    if 'tok' not in _C:
        _C['tok'] = np.load(f'{ROOT}/feat/tok_ids.npy'); _C['off'] = np.load(f'{ROOT}/feat/tok_off.npy')
        _C['rowid'] = np.load(f'{ROOT}/feat/tok_rowid.npy', allow_pickle=True)
    return _C['tok'], _C['off'], _C['rowid']

def vocab():
    if 'voc' not in _C:
        _C['voc'] = open(f'{ROOT}/feat/glove_vocab.txt', encoding='utf8', newline='').read().split('\n')
    return _C['voc']

def letter_mask():
    L = re.compile(r'[^\W\d_]+')
    return np.array([bool(L.fullmatch(w)) for w in vocab()])

def glove(dim=50):
    if dim == 50: return np.load(f'{ROOT}/feat/glove50.npy')
    return np.load(f'{ROOT}/feat/glove300.npy').astype(np.float32)

def segment_mean(V, w=None, keep=None, chunk_rows=None, dev='cuda'):
    """Per-row weighted mean of V[token] over tokens with keep[token] (vocab-level bool) and weight w[token].
    V: (vocab, d) array. Returns (rows, d) float32 and per-row weight sum."""
    tok, off, _ = load_tok()
    nv = V.shape[0]
    Vt = torch.as_tensor(np.asarray(V, np.float32), device=dev)
    wt = torch.ones(nv, device=dev) if w is None else torch.as_tensor(np.asarray(w, np.float32), device=dev)
    if keep is not None: wt = wt * torch.as_tensor(keep.astype(np.float32), device=dev)
    wt = torch.cat([wt, torch.zeros(1, device=dev)])  # index -1 (unk) -> weight 0
    Vt = torch.cat([Vt, torch.zeros(1, Vt.shape[1], device=dev)])
    R = len(off) - 1
    if chunk_rows is None: chunk_rows = max(2000, int(40000 * 50 / V.shape[1]))
    out = np.zeros((R, V.shape[1]), np.float32); ws = np.zeros(R, np.float32)
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        t = torch.as_tensor(tok[off[r0]:off[r1]].astype(np.int64), device=dev)
        t = torch.where(t < 0, torch.full_like(t, nv), t)
        lens = torch.as_tensor(np.diff(off[r0:r1 + 1]), device=dev)
        seg = torch.repeat_interleave(torch.arange(r1 - r0, device=dev), lens)
        ww = wt[t]
        acc = torch.zeros(r1 - r0, Vt.shape[1], device=dev).index_add_(0, seg, Vt[t] * ww[:, None])
        sw = torch.zeros(r1 - r0, device=dev).index_add_(0, seg, ww)
        out[r0:r1] = (acc / sw.clamp_min(1e-9)[:, None]).cpu().numpy(); ws[r0:r1] = sw.cpu().numpy()
    return out, ws

def token_counts():
    tok, _, _ = load_tok()
    t = tok[tok >= 0]
    return np.bincount(t, minlength=len(vocab()))
