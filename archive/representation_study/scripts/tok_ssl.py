"""Category 2 (token-level): from-scratch transformer over GloVe-300 token sequences, self-supervised.
Losses: MLM (top-30k vocab), masked-token NRC-VAD regression, punctuation restoration ('!'/'?' hidden in 50% of
sequences; predict at each token whether it was followed by ! or ?), and pooled-feature distillation (342 rank-gauss feats).
Probe texts (manual + eval) excluded from training. Writes feat/tok_<tag>.npy (pooled latents, all rows)."""
import sys, math; sys.path.insert(0, '/workspace/va/scripts')
from common import *
from toklib import *
import torch, torch.nn as nn, torch.nn.functional as F
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='base'); ap.add_argument('--steps', type=int, default=12000)
ap.add_argument('--d', type=int, default=256); ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--bs', type=int, default=128); ap.add_argument('--L', type=int, default=320)
ap.add_argument('--w_mlm', type=float, default=1.0); ap.add_argument('--w_vad', type=float, default=1.0)
ap.add_argument('--w_punct', type=float, default=1.0); ap.add_argument('--w_feat', type=float, default=1.0)
ap.add_argument('--w_cl', type=float, default=0.0); ap.add_argument('--infer_only', action='store_true'); ap.add_argument('--nopunct_variant', action='store_true')
args = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)
t0 = time.time(); dev = 'cuda'
tok, off, rowid = load_tok(); voc = vocab(); nv = len(voc)
w2i = {w: i for i, w in enumerate(voc)}
EXC, QUE = w2i['!'], w2i['?']
cnt = np.load(f'{ROOT}/feat/vocab_counts.npy')
TOPK = 30000
top = np.argsort(-cnt)[:TOPK]
rank = np.full(nv + 1, TOPK, np.int64); rank[top] = np.arange(TOPK)  # nv index = pad/unk
nrc_idx = np.load(f'{ROOT}/feat/nrc_vocab_idx.npy'); nrc_vad = np.load(f'{ROOT}/feat/nrc_vocab_vad.npy')
VAD = np.full((nv + 1, 3), np.nan, np.float32); VAD[nrc_idx] = nrc_vad
Xf = np.load(f'{ROOT}/feat/X_rankgauss.npy')  # (rows, 342) fp16, aligned with rowid
fe_ids = pd.read_parquet(f'{ROOT}/feat/meta.parquet', columns=['id']).id.values
assert (fe_ids == rowid).all()
tx = pd.read_parquet(f'{ROOT}/feat/text.parquet', columns=['id', 'text_en'])
probe_texts = set(tx.text_en[tx.id.isin(set(manual().id) | set(eval_set().id))])
train_rows = np.where((~tx.text_en.duplicated().values) & (~tx.text_en.isin(probe_texts).values) & (np.diff(off) > 0))[0]
print('train rows', len(train_rows), flush=True)
del tx
G = torch.tensor(np.vstack([glove(300), np.zeros((1, 300), np.float32)]), dtype=torch.float16, device=dev)
TOKg = torch.tensor(tok, device=dev); OFFg = torch.tensor(off, device=dev)
RANKg = torch.tensor(rank, device=dev); VADg = torch.tensor(VAD, device=dev)
XFg = torch.tensor(Xf, device=dev) if not args.infer_only else torch.zeros((1, Xf.shape[1]), device=dev, dtype=torch.float16)
PAD = nv  # pad / unk index into G

def batch(rows, L, hide_p=0.5, train=True):
    r = torch.as_tensor(rows, device=dev)
    st = OFFg[r]; ln = (OFFg[r + 1] - st)
    if train:  # random crop for long rows
        mx = (ln - L).clamp_min(0); st = st + (torch.rand(len(r), device=dev) * (mx + 1)).long().clamp_max(mx)
    ln = ln.clamp_max(L)
    ar = torch.arange(L, device=dev)[None]
    valid = ar < ln[:, None]
    t = TOKg[(st[:, None] + ar).clamp_max(len(TOKg) - 1)].long()
    t = torch.where(valid & (t >= 0), t, torch.full_like(t, PAD))
    # next-token punctuation labels (on original sequence)
    nxt = torch.cat([t[:, 1:], torch.full_like(t[:, :1], PAD)], 1)
    plab = torch.zeros_like(t); plab[nxt == EXC] = 1; plab[nxt == QUE] = 2
    hide = torch.zeros(len(r), dtype=torch.bool, device=dev)
    if hide_p > 0:
        hide = torch.rand(len(r), device=dev) < hide_p
        isp = ((t == EXC) | (t == QUE)) & hide[:, None]
        keep = valid & ~isp
        newpos = torch.where(keep, keep.long().cumsum(1) - 1, torch.full_like(t, L))
        t2 = torch.full((len(r), L + 1), PAD, device=dev, dtype=torch.long).scatter_(1, newpos, t)[:, :L]
        p2 = torch.zeros((len(r), L + 1), device=dev, dtype=torch.long).scatter_(1, newpos, plab)[:, :L]
        valid = torch.arange(L, device=dev)[None] < keep.sum(1, keepdim=True)
        t, plab = t2, p2
    return r, t, valid, plab, hide

class Model(nn.Module):
    def __init__(s, d, layers, L):
        super().__init__()
        s.proj = nn.Linear(300, d); s.emb_top = nn.Embedding(TOPK + 1, d); nn.init.zeros_(s.emb_top.weight)
        s.pos = nn.Embedding(L, d); s.mask_emb = nn.Parameter(torch.zeros(d)); s.cls = nn.Parameter(torch.zeros(d))
        el = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, activation='gelu', batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(el, layers); s.ln = nn.LayerNorm(d)
        s.mlm = nn.Linear(d, TOPK + 1); s.vad = nn.Linear(d, 3); s.punct = nn.Linear(d, 3)
        s.feat = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, XFg.shape[1]))
        s.clh = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 128))
    def forward(s, t, valid, mask=None):
        x = s.proj(G[t].float()) + s.emb_top(RANKg[t])
        if mask is not None: x = torch.where(mask[..., None], s.mask_emb.expand_as(x), x)
        x = x + s.pos.weight[None, :t.shape[1]]
        x = torch.cat([s.cls.expand(len(t), 1, -1), x], 1)
        kpm = torch.cat([torch.zeros(len(t), 1, dtype=torch.bool, device=dev), ~valid], 1)
        h = s.ln(s.enc(x, src_key_padding_mask=kpm))
        cls, ht = h[:, 0], h[:, 1:]
        vm = valid.float()[..., None]
        mean = (ht * vm).sum(1) / vm.sum(1).clamp_min(1)
        return ht, torch.cat([cls, mean], 1)

model = Model(args.d, args.layers, args.L).to(dev)
print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', flush=True)
opt = torch.optim.AdamW(model.parameters(), 5e-4, weight_decay=0.01, betas=(0.9, 0.98))
if args.infer_only:
    model.load_state_dict(torch.load(f'{ROOT}/feat/tok_{args.tag}.pt')); args.steps = 0
else:
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=args.steps, pct_start=0.06)
rng = np.random.default_rng(0)
for step in range(args.steps):
    model.train()
    rows = train_rows[rng.integers(0, len(train_rows), args.bs)]
    r, t, valid, plab, hide = batch(rows, args.L)
    m = valid & (torch.rand(t.shape, device=dev) < 0.15)
    rnd = torch.rand(t.shape, device=dev)
    tin = torch.where(m & (rnd < 0.1), torch.randint(0, nv, t.shape, device=dev), t)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ht, pooled = model(tin, valid, mask=m & (rnd >= 0.2))
        lm = F.cross_entropy(model.mlm(ht[m]).float(), RANKg[t[m]])
        vt = VADg[t[m]]; vk = ~torch.isnan(vt[:, 0])
        lv = F.mse_loss(model.vad(ht[m][vk]).float(), vt[vk]) * 10 if vk.any() else torch.zeros((), device=dev)
        pm = valid & hide[:, None]
        lp = F.cross_entropy(model.punct(ht[pm]).float(), plab[pm], weight=torch.tensor([1., 5., 5.], device=dev)) if pm.any() else torch.zeros((), device=dev)
        lf = F.mse_loss(model.feat(pooled).float(), XFg[r].float())
        loss = args.w_mlm * lm + args.w_vad * lv + args.w_punct * lp + args.w_feat * lf
        if args.w_cl > 0:  # SimCSE-style: second dropout view, in-batch InfoNCE
            _, pooled2 = model(t, valid)
            a = F.normalize(model.clh(pooled).float(), dim=1); b = F.normalize(model.clh(pooled2).float(), dim=1)
            lc = F.cross_entropy(a @ b.T / 0.05, torch.arange(len(a), device=dev)); loss = loss + args.w_cl * lc
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 500 == 0 or step == args.steps - 1:
        print(f'step {step} {(time.time() - t0) / 60:.1f}min mlm={lm.item():.3f} vad={lv.item():.3f} punct={lp.item():.3f} feat={lf.item():.3f}' + (f' cl={lc.item():.3f}' if args.w_cl > 0 else ''), flush=True)
if not args.infer_only: torch.save(model.state_dict(), f'{ROOT}/feat/tok_{args.tag}.pt')
# ---- inference: pooled latents for all rows (punctuation visible) + hidden-punct variant
model.eval(); sub = subset_rows(); R = len(sub)
np.save(f'{ROOT}/feat/sub_ids.npy', rowid[sub])
for hp, suf in [(0.0, ''), (1.0, '_nopunct')][:2 if args.nopunct_variant else 1]:
    out = np.zeros((R, 2 * args.d), np.float16)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in range(0, R, 256):
            rows = sub[b:b + 256]
            r, t, valid, _, _ = batch(rows, args.L, hide_p=hp, train=False)
            _, pooled = model(t, valid)
            out[b:b + len(rows)] = pooled.float().cpu().numpy()
            if (pooled.float().isnan().any()): print('nan in pooled', b)
    np.save(f'{ROOT}/feat/tok_{args.tag}{suf}.npy', out)
print('saved', time.time() - t0, flush=True)
fe_all = np.load(f'{ROOT}/feat/X_rankgauss.npy')[sub].astype(np.float32); sid = rowid[sub]
for suf in ['', '_nopunct'][:2 if args.nopunct_variant else 1]:
    Z = np.load(f'{ROOT}/feat/tok_{args.tag}{suf}.npy').astype(np.float32)
    probe_manual(Z, sid, f'ridge-manual tokSSL {args.tag}{suf} pooled')
    probe_proxy(Z, sid, f'ridge tokSSL {args.tag}{suf} pooled')
    probe_manual(np.hstack([fe_all, Z]), sid, f'ridge-manual ALLrg + tokSSL {args.tag}{suf}')
