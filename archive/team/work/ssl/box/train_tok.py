"""From-scratch token transformer on text_en (no pretrained model; GloVe-300 used as a frozen input lookup).

Self-supervised losses (no V/A labels anywhere):
  * MLM: 15% of word tokens masked (80/10/10), tied softmax over the 50k vocab;
  * punctuation restoration: every sentence-final '.', '!', '?', '...' is replaced by [EOS_P] in the input;
    a 4-way head predicts which it was (loss on French-origin rows only, where '!' is transcribed) and a binary
    '?' head is trained on all rows;
  * masked-NRC: for masked words that are in NRC-VAD v2.1, regress their V/A/D from context.
Trains on deduplicated TRAIN texts minus the proxy eval ids. Saves checkpoints to /workspace/hick/tok/ckpt_<tag>.pt
"""
import os, sys, time, math, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='/workspace/hick/tok'); ap.add_argument('--device', default='cuda')
ap.add_argument('--tag', default='base'); ap.add_argument('--d', type=int, default=256)
ap.add_argument('--layers', type=int, default=6); ap.add_argument('--heads', type=int, default=8)
ap.add_argument('--steps', type=int, default=16000); ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--seq', type=int, default=256); ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--minutes', type=float, default=40); ap.add_argument('--w_punct', type=float, default=1.0)
ap.add_argument('--w_adv', type=float, default=0.0); ap.add_argument('--w_nrc', type=float, default=1.0); ap.add_argument('--w_mlm', type=float, default=1.0)
args = ap.parse_args()
T = args.dir
torch.manual_seed(0); np.random.seed(0)
dev = args.device
import contextlib
AMP = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if dev == 'cuda' else contextlib.nullcontext
voc = open(f'{T}/vocab.txt').read().split('\n'); V = len(voc); vid = {w: i for i, w in enumerate(voc)}
PAD, UNK, MASK, CLS, NUM, EOSP = 0, 1, 2, 3, 4, 5
P_EXCL, P_Q, P_DOT, P_ELL = vid['!'], vid['?'], vid['.'], vid['...']
FIRST_WORD = vid[']'] + 1
lex = np.load(f'{T}/lex.npz')
meta = pd.read_parquet(f'{T}/meta.parquet')
off = np.load(f'{T}/offsets.npy')
tok_all = torch.from_numpy(np.load(f'{T}/tokens.npy').astype(np.int32)).to(dev)
evid = set(pd.read_parquet(f'{T}/eval_ids.parquet' if os.path.exists(f'{T}/eval_ids.parquet') else '/workspace/hick/tok/eval_ids.parquet').id)
FR = meta.source.isin(['assemblee', 'senat']).values
rows = np.flatnonzero((meta.split.values == 'train') & meta.dup_first.values & ~meta.id.isin(evid).values
                      & (np.diff(off) > 0))
print('train rows', len(rows), flush=True)
r_off = torch.from_numpy(off[rows]).to(dev); r_len = torch.from_numpy(np.diff(off)[rows]).to(dev)
r_fr = torch.from_numpy(FR[rows]).to(dev)
L = args.seq - 1


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


class Model(nn.Module):
    def __init__(s, d, layers, heads):
        super().__init__()
        s.emb = nn.Embedding(V, d); nn.init.normal_(s.emb.weight, std=0.02)
        s.register_buffer('glove', torch.from_numpy(lex['glove'].astype(np.float32)))
        s.gproj = nn.Linear(300, d, bias=False)
        s.pos = nn.Embedding(args.seq, d); nn.init.normal_(s.pos.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, activation='gelu', batch_first=True,
                                           norm_first=True)
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d)
        s.mlm_t = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d)); s.mlm_b = nn.Parameter(torch.zeros(V))
        s.punct = nn.Linear(d, 4); s.quest = nn.Linear(d, 1); s.nrc = nn.Linear(d, 3)
        s.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))   # domain critic (French-origin vs English)

    def forward(s, x):
        h = s.emb(x) + s.gproj(s.glove[x]) + s.pos.weight[None, :x.shape[1]]
        h = s.norm(s.enc(h, src_key_padding_mask=(x == PAD)))
        return h

    def mlm_logits(s, h):
        return s.mlm_t(h) @ s.emb.weight.T + s.mlm_b


def batch(bs):
    i = torch.randint(0, len(rows), (bs,), device=dev)
    ln = r_len[i]; st = (torch.rand(bs, device=dev) * (ln - L).clamp(min=0).float()).long()
    ar = torch.arange(L, device=dev)[None]
    valid = ar < ln[:, None].clamp(max=L)
    pos = (r_off[i] + st)[:, None] + ar
    t = torch.where(valid, tok_all[pos.clamp(max=len(tok_all) - 1)].long(), torch.zeros_like(pos))
    t = torch.cat([torch.full((bs, 1), CLS, device=dev, dtype=torch.long), t], 1)
    return t, r_fr[i]


def corrupt(t):
    """Hide sentence-final punctuation, then MLM-mask 15% of word tokens."""
    pt = torch.full_like(t, -100)
    for c, k in ((P_DOT, 0), (P_EXCL, 1), (P_Q, 2), (P_ELL, 3)):
        pt[t == c] = k
    x = torch.where(pt >= 0, torch.full_like(t, EOSP), t)
    word = (t >= FIRST_WORD) | (t == NUM) | (t == UNK)
    m = word & (torch.rand(t.shape, device=dev) < 0.15)
    r = torch.rand(t.shape, device=dev)
    x = torch.where(m & (r < 0.8), torch.full_like(t, MASK), x)
    x = torch.where(m & (r >= 0.8) & (r < 0.9), torch.randint(FIRST_WORD, V, t.shape, device=dev), x)
    return x, pt, m


nrc = torch.from_numpy(lex['nrc']).to(dev); nrc_m = torch.from_numpy(lex['nrc_mask']).to(dev)

if __name__ == '__main__':
    model = Model(args.d, args.layers, args.heads).to(dev)
    print('params', sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 'M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    t0 = time.time(); agg = {}
    for step in range(args.steps):
        t, fr = batch(args.bs)
        x, pt, m = corrupt(t)
        with AMP():
            h = model(x)
            hm = h[m]
            l_mlm = F.cross_entropy(model.mlm_logits(hm).float(), t[m])
            pm = pt >= 0
            frm = pm & fr[:, None]
            l_p = F.cross_entropy(model.punct(h[frm]).float(), pt[frm]) if frm.any() else h.sum() * 0
            l_q = F.binary_cross_entropy_with_logits(model.quest(h[pm]).float().squeeze(-1), (pt[pm] == 2).float())
            nm = m & nrc_m[t]
            l_n = F.mse_loss(model.nrc(h[nm]).float(), nrc[t[nm]]) if nm.any() else h.sum() * 0
            if args.w_adv > 0:   # gradient reversal at the hidden sentence ends the punctuation heads read
                lam = args.w_adv * min(1.0, step / 2000)
                he = GradRev.apply(h[pm], lam)
                l_a = F.binary_cross_entropy_with_logits(model.adv(he).float().squeeze(-1),
                                                         fr[:, None].expand_as(pm)[pm].float())
            else:
                l_a = h.sum() * 0
            loss = args.w_mlm * l_mlm + args.w_punct * (l_p + l_q) + args.w_nrc * 4 * l_n + l_a
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        for k, v in (('mlm', l_mlm), ('punct', l_p), ('q', l_q), ('nrc', l_n), ('adv', l_a)):
            agg[k] = agg.get(k, 0) + v.item() if step % 50 == 0 else agg.get(k, 0)
        if step % 500 == 0:
            el = time.time() - t0
            print(f'step {step} {el/60:.1f}min ' + ' '.join(f'{k}={v/ max(1, (step // 50) % 10 + 1):.3f}' for k, v in agg.items()), flush=True)
            agg = {}
        if (step + 1) % 2000 == 0 or time.time() - t0 > args.minutes * 60:
            torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step}, f'{T}/ckpt_{args.tag}.pt')
            if time.time() - t0 > args.minutes * 60:
                print('time budget reached at step', step, flush=True); break
    torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step}, f'{T}/ckpt_{args.tag}.pt')
    print('done', flush=True)
