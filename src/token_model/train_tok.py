"""From-scratch token transformer on ``text_en`` with frozen GloVe-300 lookup.

Self-supervised pretext objectives (no V/A sentiment labels):
  * MLM: 15% of word tokens masked (80/10/10) with tied softmax over 50k vocab.
  * Punctuation restoration: sentence-final '.', '!', '?', '...' are replaced
    by [EOS_P]; a 4-way head predicts punctuation on French-origin rows and a
    binary '?' head trains on all rows.
  * Masked NRC-VAD regression: for masked tokens in NRC-VAD v2.1, regress
    V/A/D scores from surrounding context.

Trains on deduplicated TRAIN texts excluding the held-out evaluation IDs and
saves checkpoints to ``<dir>/ckpt_<tag>.pt``.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PACKAGE = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dir", default=str(PACKAGE / "outputs" / "token_data"))
parser.add_argument("--device", default="cuda")
parser.add_argument("--tag", default="base")
parser.add_argument("--d", type=int, default=256)
parser.add_argument("--layers", type=int, default=6)
parser.add_argument("--heads", type=int, default=8)
parser.add_argument("--steps", type=int, default=16_000)
parser.add_argument("--bs", type=int, default=256)
parser.add_argument("--seq", type=int, default=256)
parser.add_argument("--lr", type=float, default=6e-4)
parser.add_argument("--minutes", type=float, default=40.0)
parser.add_argument("--w_punct", type=float, default=1.0)
parser.add_argument("--w_adv", type=float, default=0.0)
parser.add_argument("--w_nrc", type=float, default=1.0)
parser.add_argument("--w_mlm", type=float, default=1.0)
args = parser.parse_args()

T = args.dir
torch.manual_seed(0)
np.random.seed(0)
dev = args.device

AMP = (
    (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    if dev == "cuda"
    else contextlib.nullcontext
)

voc = Path(f"{T}/vocab.txt").read_text().split("\n")
V = len(voc)
vid = {word: idx for idx, word in enumerate(voc)}
PAD, UNK, MASK, CLS, NUM, EOSP = 0, 1, 2, 3, 4, 5
P_EXCL, P_Q, P_DOT, P_ELL = vid["!"], vid["?"], vid["."], vid["..."]
FIRST_WORD = vid["]"] + 1

lex = np.load(f"{T}/lex.npz")
meta = pd.read_parquet(f"{T}/meta.parquet")
off = np.load(f"{T}/offsets.npy")
tok_all = torch.from_numpy(np.load(f"{T}/tokens.npy").astype(np.int32)).to(dev)

eval_ids_path = (
    f"{T}/eval_ids.parquet"
    if os.path.exists(f"{T}/eval_ids.parquet")
    else str(PACKAGE / "data" / "training" / "token_eval_ids.parquet")
)
evid = set(pd.read_parquet(eval_ids_path)["id"])

FR = meta["source"].isin(["assemblee", "senat"]).to_numpy()
rows = np.flatnonzero(
    (meta["split"].to_numpy() == "train")
    & meta["dup_first"].to_numpy()
    & ~meta["id"].isin(evid).to_numpy()
    & (np.diff(off) > 0)
)
print("train rows", len(rows), flush=True)
r_off = torch.from_numpy(off[rows]).to(dev)
r_len = torch.from_numpy(np.diff(off)[rows]).to(dev)
r_fr = torch.from_numpy(FR[rows]).to(dev)
L = args.seq - 1


class GradRev(torch.autograd.Function):
    """Gradient reversal layer for optional domain-adversarial regularization."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


class Model(nn.Module):
    """Pre-norm Transformer encoder with MLM, punctuation, and NRC-VAD heads."""

    def __init__(self, d: int, layers: int, heads: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.register_buffer("glove", torch.from_numpy(lex["glove"].astype(np.float32)))
        self.gproj = nn.Linear(300, d, bias=False)
        self.pos = nn.Embedding(args.seq, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d,
            heads,
            4 * d,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.mlm_t = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.mlm_b = nn.Parameter(torch.zeros(V))
        self.punct = nn.Linear(d, 4)
        self.quest = nn.Linear(d, 1)
        self.nrc = nn.Linear(d, 3)
        # Domain critic distinguishing French-origin vs. English-origin excerpts.
        self.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x) + self.gproj(self.glove[x]) + self.pos.weight[None, : x.shape[1]]
        return self.norm(self.enc(h, src_key_padding_mask=(x == PAD)))

    def mlm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlm_t(h) @ self.emb.weight.T + self.mlm_b


def batch(bs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of token windows prefixed with [CLS]."""
    idx = torch.randint(0, len(rows), (bs,), device=dev)
    ln = r_len[idx]
    start = (torch.rand(bs, device=dev) * (ln - L).clamp(min=0).float()).long()
    ar = torch.arange(L, device=dev)[None]
    valid = ar < ln[:, None].clamp(max=L)
    pos = (r_off[idx] + start)[:, None] + ar
    tokens = torch.where(
        valid, tok_all[pos.clamp(max=len(tok_all) - 1)].long(), torch.zeros_like(pos)
    )
    tokens = torch.cat(
        [torch.full((bs, 1), CLS, device=dev, dtype=torch.long), tokens], dim=1
    )
    return tokens, r_fr[idx]


def corrupt(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hide sentence-final punctuation and apply 15% BERT-style MLM masking."""
    pt = torch.full_like(tokens, -100)
    for tok_id, class_idx in ((P_DOT, 0), (P_EXCL, 1), (P_Q, 2), (P_ELL, 3)):
        pt[tokens == tok_id] = class_idx
    x = torch.where(pt >= 0, torch.full_like(tokens, EOSP), tokens)
    is_word = (tokens >= FIRST_WORD) | (tokens == NUM) | (tokens == UNK)
    mask = is_word & (torch.rand(tokens.shape, device=dev) < 0.15)
    rand_draw = torch.rand(tokens.shape, device=dev)
    x = torch.where(mask & (rand_draw < 0.8), torch.full_like(tokens, MASK), x)
    x = torch.where(
        mask & (rand_draw >= 0.8) & (rand_draw < 0.9),
        torch.randint(FIRST_WORD, V, tokens.shape, device=dev),
        x,
    )
    return x, pt, mask


nrc = torch.from_numpy(lex["nrc"]).to(dev)
nrc_m = torch.from_numpy(lex["nrc_mask"]).to(dev)


if __name__ == "__main__":
    model = Model(args.d, args.layers, args.heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print("params", n_params, "M", flush=True)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01
    )
    warmup_steps = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps)
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / args.steps))),
    )
    t0 = time.time()
    agg: dict[str, float] = {}
    step = 0
    for step in range(args.steps):
        t, fr = batch(args.bs)
        x, pt, m = corrupt(t)
        with AMP():
            h = model(x)
            hm = h[m]
            l_mlm = F.cross_entropy(model.mlm_logits(hm).float(), t[m])
            pm = pt >= 0
            frm = pm & fr[:, None]
            l_p = (
                F.cross_entropy(model.punct(h[frm]).float(), pt[frm])
                if frm.any()
                else h.sum() * 0
            )
            l_q = F.binary_cross_entropy_with_logits(
                model.quest(h[pm]).float().squeeze(-1), (pt[pm] == 2).float()
            )
            nm = m & nrc_m[t]
            l_n = (
                F.mse_loss(model.nrc(h[nm]).float(), nrc[t[nm]])
                if nm.any()
                else h.sum() * 0
            )
            if args.w_adv > 0:
                lam = args.w_adv * min(1.0, step / 2000)
                he = GradRev.apply(h[pm], lam)
                l_a = F.binary_cross_entropy_with_logits(
                    model.adv(he).float().squeeze(-1),
                    fr[:, None].expand_as(pm)[pm].float(),
                )
            else:
                l_a = h.sum() * 0
            loss = (
                args.w_mlm * l_mlm
                + args.w_punct * (l_p + l_q)
                + args.w_nrc * 4 * l_n
                + l_a
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        for key, val in (("mlm", l_mlm), ("punct", l_p), ("q", l_q), ("nrc", l_n), ("adv", l_a)):
            if step % 50 == 0:
                agg[key] = agg.get(key, 0.0) + val.item()
        if step % 500 == 0:
            elapsed_min = (time.time() - t0) / 60.0
            denom = max(1, (step // 50) % 10 + 1)
            metrics_str = " ".join(f"{k}={v / denom:.3f}" for k, v in agg.items())
            print(f"step {step} {elapsed_min:.1f}min {metrics_str}", flush=True)
            agg = {}
        if (step + 1) % 2000 == 0 or time.time() - t0 > args.minutes * 60:
            torch.save(
                {"model": model.state_dict(), "args": vars(args), "step": step},
                f"{T}/ckpt_{args.tag}.pt",
            )
            if time.time() - t0 > args.minutes * 60:
                print("time budget reached at step", step, flush=True)
                break

    torch.save(
        {"model": model.state_dict(), "args": vars(args), "step": step},
        f"{T}/ckpt_{args.tag}.pt",
    )
    print("done", flush=True)
