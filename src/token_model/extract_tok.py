"""Extract representations and zero-shot pretext outputs from a token transformer.

Inference keeps sentence-final punctuation hidden ([EOS_P]), matching training.
Per row (255-token windows aggregated by token count):
  * ``tm_*``: mean-pooled final hidden state; ``tc_*``: [CLS] state.
  * ``tok_pexcl`` / ``tok_pq`` / ``tok_pell``: mean predicted P('!'), P('?'),
    P('...') over hidden sentence ends.
  * ``tok_cV`` / ``tok_cA`` / ``tok_cD``: context-only NRC prediction averaged
    across all word positions (each word masked once over 7 stride passes).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PACKAGE = Path(__file__).resolve().parents[2]

sys.argv, rest = sys.argv[:1], sys.argv[1:]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", default=str(PACKAGE / "outputs" / "token_data"))
parser.add_argument("--tag", default="base")
parser.add_argument("--all", action="store_true")
parser.add_argument("--ids", default=None)
parser.add_argument("--ckpt", default=None)
parser.add_argument("--device", default=None)
args = parser.parse_args(rest)

ckpt_path = args.ckpt or str(PACKAGE / "models" / "token" / "ckpt_base.pt")
checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sys.argv = (
    ["train_tok"]
    + [item for k, v in checkpoint["args"].items() for item in (f"--{k}", str(v))]
    + ["--dir", args.data_dir]
    + (["--device", args.device] if args.device else [])
)

import train_tok as T  # noqa: E402 - relies on checkpoint argv setup above.

model = T.Model(T.args.d, T.args.layers, T.args.heads).to(T.dev)
model.load_state_dict(checkpoint["model"], strict=False)
model.eval()

meta = T.meta
if args.ids:
    target_ids = set(pd.read_parquet(args.ids)["id"])
    sel = np.flatnonzero(meta["id"].isin(target_ids).to_numpy())
elif args.all:
    sel = np.flatnonzero(meta["split"].to_numpy() == "test")
else:
    sel = np.flatnonzero(meta["id"].isin(T.evid).to_numpy())

off = T.off
L = T.L
tok = T.tok_all
batch_size = 256

# Build sliding windows: (selected_row_idx, flat_token_start, valid_length).
windows = []
for row_k, row_idx in enumerate(sel):
    length = off[row_idx + 1] - off[row_idx]
    for start in range(0, max(length, 1), L):
        windows.append((row_k, off[row_idx] + start, max(0, min(L, length - start))))
windows_arr = np.asarray(windows)

acc = {
    key: np.zeros((len(sel),) + shape, dtype=np.float64)
    for key, shape in (
        ("tm", (T.args.d,)),
        ("tc", (T.args.d,)),
        ("w", ()),
        ("pexcl", ()),
        ("pq", ()),
        ("pell", ()),
        ("neos", ()),
        ("cV", ()),
        ("cA", ()),
        ("cD", ()),
        ("nw", ()),
    )
}
ar = torch.arange(L, device=T.dev)[None]


def accumulate(key: str, row_indices: np.ndarray, values: torch.Tensor) -> None:
    """Add window-level values into per-row accumulators."""
    np.add.at(acc[key], row_indices, values.double().cpu().numpy())


with torch.no_grad(), T.AMP():
    for i in range(0, len(windows_arr), batch_size):
        w = torch.from_numpy(windows_arr[i : i + batch_size]).to(T.dev)
        valid = ar < w[:, 2:3]
        t = torch.where(
            valid,
            tok[(w[:, 1:2] + ar).clamp(max=len(tok) - 1)].long(),
            torch.zeros_like(ar),
        )
        t = torch.cat(
            [torch.full((len(w), 1), T.CLS, device=T.dev, dtype=torch.long), t], dim=1
        )
        eos = (t == T.P_DOT) | (t == T.P_EXCL) | (t == T.P_Q) | (t == T.P_ELL)
        x = torch.where(eos, torch.full_like(t, T.EOSP), t)
        h = model(x).float()

        mask = (x != T.PAD).float()
        tm = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        pp = F.softmax(model.punct(h).float(), dim=-1)
        pq = torch.sigmoid(model.quest(h).float()).squeeze(-1)
        e_mask = eos.float()
        word = ((t >= T.FIRST_WORD) | (t == T.NUM) | (t == T.UNK)).float()

        cv = torch.zeros(t.shape + (3,), device=T.dev)
        grp = torch.arange(t.shape[1], device=T.dev)[None].expand_as(t) % 7
        for g in range(7):
            mg = (grp == g) & (word > 0)
            hg = model(torch.where(mg, torch.full_like(x, T.MASK), x)).float()
            cv += model.nrc(hg).float() * mg[..., None].float()

        row_k = w[:, 0].cpu().numpy()
        wt = w[:, 2].float().clamp(min=1)
        accumulate("tm", row_k, tm * wt[:, None])
        accumulate("tc", row_k, h[:, 0] * wt[:, None])
        accumulate("w", row_k, wt)
        accumulate("pexcl", row_k, (pp[..., 1] * e_mask).sum(1))
        accumulate("pell", row_k, (pp[..., 3] * e_mask).sum(1))
        accumulate("pq", row_k, (pq * e_mask).sum(1))
        accumulate("neos", row_k, e_mask.sum(1))
        accumulate("nw", row_k, word.sum(1))
        for j, key in enumerate(("cV", "cA", "cD")):
            accumulate(key, row_k, (cv[..., j] * word).sum(1))

out: dict[str, np.ndarray] = {"id": meta["id"].to_numpy()[sel]}
weights = acc["w"]
for j in range(T.args.d):
    out[f"tm_{j}"] = acc["tm"][:, j] / weights
    out[f"tc_{j}"] = acc["tc"][:, j] / weights

ne = np.maximum(acc["neos"], 1.0)
nw = np.maximum(acc["nw"], 1.0)
out.update(
    tok_pexcl=acc["pexcl"] / ne,
    tok_pq=acc["pq"] / ne,
    tok_pell=acc["pell"] / ne,
    tok_cV=acc["cV"] / nw,
    tok_cA=acc["cA"] / nw,
    tok_cD=acc["cD"] / nw,
    tok_pexcl_sum=acc["pexcl"],
    tok_neos=acc["neos"],
)
suffix = f'{"_all" if args.all else ""}{"_ids" if args.ids else ""}'
out_path = Path(T.T) / f"tokfeat_{args.tag}{suffix}.parquet"
pd.DataFrame(out).to_parquet(out_path)
print("wrote", len(sel), "rows")
