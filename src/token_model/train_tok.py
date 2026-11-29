"""Train a small token transformer from scratch on the English text view.

No pretrained language model is used; GloVe-300 vectors are a frozen input
lookup. Only self-supervised losses are used (no V/A labels):

* MLM: 15% of word tokens are masked (80/10/10), with a softmax tied to
  the 50k-word input embedding;
* punctuation restoration: every sentence-final '.', '!', '?', '...' is
  replaced by [EOS_P]; a 4-way head predicts which one it was (loss on
  French-origin rows only, where '!' is transcribed) and a binary '?' head
  is trained on all rows;
* masked NRC: for masked words found in NRC-VAD v2.1, regress their
  valence/arousal/dominance from context.

Training rows are de-duplicated TRAIN texts, minus the evaluation IDs.
Run ``prepare_token_data.py`` first.

Usage:
    python src/token_model/train_tok.py [--device cpu] [--steps N] ...
"""
import argparse
import contextlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

PACKAGE = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PACKAGE / 'outputs' / 'token_data'
DEFAULT_EVAL_IDS = PACKAGE / 'data' / 'training' / 'token_eval_ids.parquet'
FRENCH_SOURCES = ['assemblee', 'senat']

# Special token IDs (first entries of vocab.txt).
PAD, UNK, MASK, CLS, NUM, EOSP = 0, 1, 2, 3, 4, 5

MASK_RATE = 0.15
WARMUP_STEPS = 1000
ADVERSARY_RAMP_STEPS = 2000
LOG_EVERY = 500
SAVE_EVERY = 2000


def build_parser():
    """Return the command-line parser (also used to rebuild saved args)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--dir', default=str(DEFAULT_DATA_DIR),
                        help='token data directory')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tag', default='base', help='checkpoint name')
    parser.add_argument('--d', type=int, default=256, help='model width')
    parser.add_argument('--layers', type=int, default=6)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--steps', type=int, default=16000)
    parser.add_argument('--bs', type=int, default=256, help='batch size')
    parser.add_argument('--seq', type=int, default=256, help='window size')
    parser.add_argument('--lr', type=float, default=6e-4)
    parser.add_argument('--minutes', type=float, default=40,
                        help='wall-clock time budget')
    parser.add_argument('--w_punct', type=float, default=1.0)
    parser.add_argument('--w_adv', type=float, default=0.0)
    parser.add_argument('--w_nrc', type=float, default=1.0)
    parser.add_argument('--w_mlm', type=float, default=1.0)
    return parser


def autocast(device):
    """Return a bfloat16 autocast context on CUDA, a no-op elsewhere."""
    if device == 'cuda':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


class Corpus:
    """Token arrays, vocabulary and lexicons loaded from ``data_dir``."""

    def __init__(self, data_dir, device):
        data_dir = Path(data_dir)
        self.device = device
        self.vocab = (data_dir / 'vocab.txt').read_text().split('\n')
        self.vocab_size = len(self.vocab)
        index = {word: j for j, word in enumerate(self.vocab)}
        self.p_excl, self.p_q = index['!'], index['?']
        self.p_dot, self.p_ell = index['.'], index['...']
        self.first_word = index[']'] + 1  # Words follow the punctuation.

        self.lex = np.load(data_dir / 'lex.npz')
        self.meta = pd.read_parquet(data_dir / 'meta.parquet')
        self.offsets = np.load(data_dir / 'offsets.npy')
        self.tokens = torch.from_numpy(
            np.load(data_dir / 'tokens.npy').astype(np.int32)).to(device)
        eval_path = data_dir / 'eval_ids.parquet'
        if not eval_path.exists():
            eval_path = DEFAULT_EVAL_IDS
        self.eval_ids = set(pd.read_parquet(eval_path).id)

        self.nrc = torch.from_numpy(self.lex['nrc']).to(device)
        self.nrc_mask = torch.from_numpy(self.lex['nrc_mask']).to(device)
        self._select_training_rows()

    def _select_training_rows(self):
        """Keep unique, non-empty TRAIN rows that are not evaluation rows."""
        meta = self.meta
        lengths = np.diff(self.offsets)
        rows = np.flatnonzero(
            (meta.split.values == 'train') & meta.dup_first.values
            & ~meta.id.isin(self.eval_ids).values & (lengths > 0))
        french = meta.source.isin(FRENCH_SOURCES).values
        self.rows = rows
        self.row_offsets = torch.from_numpy(self.offsets[rows]).to(
            self.device)
        self.row_lengths = torch.from_numpy(lengths[rows]).to(self.device)
        self.row_french = torch.from_numpy(french[rows]).to(self.device)
        print('train rows', len(rows), flush=True)

    def is_word(self, tokens):
        """Boolean mask of word-like tokens (words, numbers, unknowns)."""
        return ((tokens >= self.first_word) | (tokens == NUM)
                | (tokens == UNK))

    def is_sentence_end(self, tokens):
        """Boolean mask of sentence-final punctuation tokens."""
        return ((tokens == self.p_dot) | (tokens == self.p_excl)
                | (tokens == self.p_q) | (tokens == self.p_ell))


class GradRev(torch.autograd.Function):
    """Gradient reversal layer: identity forward, ``-lam * grad`` back."""

    @staticmethod
    def forward(ctx, x, lam):
        """Return ``x`` unchanged and remember ``lam``."""
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        """Reverse and scale the incoming gradient."""
        return -ctx.lam * grad, None


class Model(nn.Module):
    """Pre-norm transformer encoder with self-supervised heads.

    Attribute names are part of the saved checkpoint format; do not rename.
    """

    def __init__(self, vocab_size, glove, d, layers, heads, seq_len):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.register_buffer(
            'glove', torch.from_numpy(glove.astype(np.float32)))
        self.gproj = nn.Linear(300, d, bias=False)
        self.pos = nn.Embedding(seq_len, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout=0.1, activation='gelu',
            batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers,
                                         enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.mlm_t = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                   nn.LayerNorm(d))
        self.mlm_b = nn.Parameter(torch.zeros(vocab_size))
        self.punct = nn.Linear(d, 4)  # '.', '!', '?', '...'
        self.quest = nn.Linear(d, 1)  # is it a question mark?
        self.nrc = nn.Linear(d, 3)    # NRC valence, arousal, dominance
        # Domain critic (French-origin vs English), used with GradRev.
        self.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                 nn.Linear(d, 1))

    def forward(self, x):
        """Return final hidden states of shape (batch, length, d)."""
        h = (self.emb(x) + self.gproj(self.glove[x])
             + self.pos.weight[None, :x.shape[1]])
        return self.norm(self.enc(h, src_key_padding_mask=(x == PAD)))

    def mlm_logits(self, h):
        """Masked-token logits over the vocabulary (tied embedding)."""
        return self.mlm_t(h) @ self.emb.weight.T + self.mlm_b


def build_model(corpus, args):
    """Create a ``Model`` sized by ``args`` on ``corpus.device``."""
    model = Model(corpus.vocab_size, corpus.lex['glove'], args.d,
                  args.layers, args.heads, args.seq)
    return model.to(corpus.device)


def sample_batch(corpus, batch_size, window):
    """Sample random windows of training rows, prefixed with [CLS].

    Returns:
        (tokens, is_french): (batch, window + 1) IDs and a row flag.
    """
    device = corpus.device
    rows = torch.randint(0, len(corpus.rows), (batch_size,), device=device)
    lengths = corpus.row_lengths[rows]
    max_start = (lengths - window).clamp(min=0).float()
    start = (torch.rand(batch_size, device=device) * max_start).long()
    steps = torch.arange(window, device=device)[None]
    valid = steps < lengths[:, None].clamp(max=window)
    positions = (corpus.row_offsets[rows] + start)[:, None] + steps
    positions = positions.clamp(max=len(corpus.tokens) - 1)
    tokens = torch.where(valid, corpus.tokens[positions].long(),
                         torch.zeros_like(positions))
    cls = torch.full((batch_size, 1), CLS, device=device, dtype=torch.long)
    return torch.cat([cls, tokens], 1), corpus.row_french[rows]


def corrupt(tokens, corpus):
    """Hide sentence-final punctuation, then MLM-mask 15% of word tokens.

    Returns:
        (inputs, punct_targets, mlm_mask): ``punct_targets`` is -100
        where there is no hidden punctuation.
    """
    device = corpus.device
    punct = torch.full_like(tokens, -100)
    for token_id, label in ((corpus.p_dot, 0), (corpus.p_excl, 1),
                            (corpus.p_q, 2), (corpus.p_ell, 3)):
        punct[tokens == token_id] = label
    inputs = torch.where(punct >= 0, torch.full_like(tokens, EOSP), tokens)

    masked = corpus.is_word(tokens) & (
        torch.rand(tokens.shape, device=device) < MASK_RATE)
    draw = torch.rand(tokens.shape, device=device)
    inputs = torch.where(masked & (draw < 0.8),
                         torch.full_like(tokens, MASK), inputs)
    random_words = torch.randint(corpus.first_word, corpus.vocab_size,
                                 tokens.shape, device=device)
    inputs = torch.where(masked & (draw >= 0.8) & (draw < 0.9),
                         random_words, inputs)
    return inputs, punct, masked


def compute_losses(model, corpus, args, tokens, is_french, step):
    """Return a dict of the individual losses for one batch."""
    inputs, punct, masked = corrupt(tokens, corpus)
    h = model(inputs)
    zero = h.sum() * 0

    losses = {'mlm': F.cross_entropy(
        model.mlm_logits(h[masked]).float(), tokens[masked])}

    hidden_end = punct >= 0
    french_end = hidden_end & is_french[:, None]
    losses['punct'] = (F.cross_entropy(model.punct(h[french_end]).float(),
                                       punct[french_end])
                       if french_end.any() else zero)
    losses['q'] = F.binary_cross_entropy_with_logits(
        model.quest(h[hidden_end]).float().squeeze(-1),
        (punct[hidden_end] == 2).float())

    nrc_words = masked & corpus.nrc_mask[tokens]
    losses['nrc'] = (F.mse_loss(model.nrc(h[nrc_words]).float(),
                                corpus.nrc[tokens[nrc_words]])
                     if nrc_words.any() else zero)

    if args.w_adv > 0:
        # Gradient reversal at the hidden sentence ends that the
        # punctuation heads read, to remove the language signal.
        lam = args.w_adv * min(1.0, step / ADVERSARY_RAMP_STEPS)
        reversed_h = GradRev.apply(h[hidden_end], lam)
        domain = is_french[:, None].expand_as(hidden_end)[hidden_end]
        losses['adv'] = F.binary_cross_entropy_with_logits(
            model.adv(reversed_h).float().squeeze(-1), domain.float())
    else:
        losses['adv'] = zero
    return losses


def total_loss(losses, args):
    """Weighted sum of the individual losses."""
    return (args.w_mlm * losses['mlm']
            + args.w_punct * (losses['punct'] + losses['q'])
            + args.w_nrc * 4 * losses['nrc'] + losses['adv'])


def save_checkpoint(model, args, step):
    """Save weights and training arguments to ``<dir>/ckpt_<tag>.pt``."""
    torch.save({'model': model.state_dict(), 'args': vars(args),
                'step': step}, f'{args.dir}/ckpt_{args.tag}.pt')


def train(args):
    """Run the training loop described in the module docstring."""
    torch.manual_seed(0)
    np.random.seed(0)
    corpus = Corpus(args.dir, args.device)
    model = build_model(corpus, args)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('params', n_params / 1e6, 'M', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.98), weight_decay=0.01)

    def learning_rate_factor(step):
        warmup = min(1, (step + 1) / WARMUP_STEPS)
        cosine = 0.5 * (1 + math.cos(math.pi * min(1, step / args.steps)))
        return warmup * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                  learning_rate_factor)
    window = args.seq - 1
    start, running = time.time(), {}
    step = 0
    for step in range(args.steps):
        tokens, is_french = sample_batch(corpus, args.bs, window)
        with autocast(args.device):
            losses = compute_losses(model, corpus, args, tokens, is_french,
                                    step)
            loss = total_loss(losses, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Losses are sampled every 50 steps to limit GPU synchronisation.
        for name, value in losses.items():
            running[name] = running.get(name, 0)
            if step % 50 == 0:
                running[name] += value.item()
        if step % LOG_EVERY == 0:
            minutes = (time.time() - start) / 60
            samples = max(1, (step // 50) % 10 + 1)
            summary = ' '.join(f'{name}={total / samples:.3f}'
                               for name, total in running.items())
            print(f'step {step} {minutes:.1f}min {summary}', flush=True)
            running = {}

        out_of_time = time.time() - start > args.minutes * 60
        if (step + 1) % SAVE_EVERY == 0 or out_of_time:
            save_checkpoint(model, args, step)
            if out_of_time:
                print('time budget reached at step', step, flush=True)
                break
    save_checkpoint(model, args, step)
    print('done', flush=True)


def main():
    """Command-line entry point."""
    train(build_parser().parse_args())


if __name__ == '__main__':
    main()
