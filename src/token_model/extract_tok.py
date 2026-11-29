"""Extract features from a trained token transformer.

Rows are split into windows of ``seq - 1`` tokens; window results are
averaged, weighted by window length. As in training, sentence-final
punctuation is hidden behind [EOS_P]. Features per row:

* ``tm_*``: mean-pooled final hidden state; ``tc_*``: [CLS] state;
* ``tok_pexcl`` / ``tok_pq`` / ``tok_pell``: mean predicted probability of
  '!', '?' and '...' at the hidden sentence ends;
* ``tok_cV`` / ``tok_cA`` / ``tok_cD``: context-only NRC prediction,
  averaged over word positions. Each word is masked exactly once across
  7 passes, so its value comes from its context only.

By default the evaluation rows are processed; ``--all`` processes every
TEST row and ``--ids FILE`` the rows listed in a parquet file.

Usage:
    python src/token_model/extract_tok.py [--all | --ids FILE]
        [--ckpt PATH] [--device cpu]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train_tok import (
    CLS,
    EOSP,
    MASK,
    PACKAGE,
    PAD,
    Corpus,
    autocast,
    build_model,
    build_parser,
)

DEFAULT_CHECKPOINT = PACKAGE / 'models' / 'token' / 'ckpt_base.pt'
BATCH_SIZE = 256
MASK_PASSES = 7
SCALAR_KEYS = ('w', 'pexcl', 'pq', 'pell', 'neos', 'cV', 'cA', 'cD', 'nw')


def parse_args():
    """Parse the extraction command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--data-dir',
                        default=str(PACKAGE / 'outputs' / 'token_data'))
    parser.add_argument('--tag', default='base',
                        help='name used in the output file')
    parser.add_argument('--all', action='store_true',
                        help='process every TEST row')
    parser.add_argument('--ids', default=None,
                        help='parquet file with an id column')
    parser.add_argument('--ckpt', default=None, help='checkpoint path')
    parser.add_argument('--device', default=None)
    return parser.parse_args()


def load_model(options):
    """Load the checkpoint, its training arguments, corpus and model."""
    checkpoint = torch.load(options.ckpt or DEFAULT_CHECKPOINT,
                            map_location='cpu', weights_only=False)
    saved = checkpoint['args']
    argv = [item for key, value in saved.items()
            for item in (f'--{key}', str(value))]
    argv += ['--dir', options.data_dir]
    if options.device:
        argv += ['--device', options.device]
    train_args = build_parser().parse_args(argv)

    corpus = Corpus(train_args.dir, train_args.device)
    model = build_model(corpus, train_args)
    model.load_state_dict(checkpoint['model'], strict=False)
    model.eval()
    return train_args, corpus, model


def select_rows(corpus, options):
    """Return the indices of the rows to process."""
    meta = corpus.meta
    if options.ids:
        wanted = set(pd.read_parquet(options.ids).id)
        return np.flatnonzero(meta.id.isin(wanted).values)
    if options.all:
        return np.flatnonzero(meta.split.values == 'test')
    return np.flatnonzero(meta.id.isin(corpus.eval_ids).values)


def make_windows(offsets, rows, window):
    """List ``(row position, token start, length)`` for every window."""
    windows = []
    for k, row in enumerate(rows):
        length = offsets[row + 1] - offsets[row]
        for start in range(0, max(length, 1), window):
            windows.append((k, offsets[row] + start,
                            max(0, min(window, length - start))))
    return np.array(windows)


def window_tokens(corpus, batch, steps):
    """Gather the token IDs of a batch of windows, prefixed with [CLS]."""
    valid = steps < batch[:, 2:3]
    positions = (batch[:, 1:2] + steps).clamp(max=len(corpus.tokens) - 1)
    tokens = torch.where(valid, corpus.tokens[positions].long(),
                         torch.zeros_like(steps))
    cls = torch.full((len(batch), 1), CLS, device=corpus.device,
                     dtype=torch.long)
    return torch.cat([cls, tokens], 1)


def context_nrc(model, corpus, inputs, tokens, is_word):
    """NRC predictions where each word is seen only through its context."""
    nrc = torch.zeros(tokens.shape + (3,), device=corpus.device)
    group = (torch.arange(tokens.shape[1], device=corpus.device)[None]
             .expand_as(tokens) % MASK_PASSES)
    for g in range(MASK_PASSES):
        hidden = (group == g) & is_word
        masked = torch.where(hidden, torch.full_like(inputs, MASK), inputs)
        nrc += model.nrc(model(masked).float()) * hidden[..., None].float()
    return nrc


def extract(model, corpus, rows, d, window):
    """Accumulate length-weighted window sums for every selected row."""
    acc = {'tm': np.zeros((len(rows), d)), 'tc': np.zeros((len(rows), d))}
    acc.update({key: np.zeros(len(rows)) for key in SCALAR_KEYS})
    windows = make_windows(corpus.offsets, rows, window)
    steps = torch.arange(window, device=corpus.device)[None]

    with torch.no_grad(), autocast(corpus.device):
        for i in range(0, len(windows), BATCH_SIZE):
            batch = torch.from_numpy(windows[i:i + BATCH_SIZE]).to(
                corpus.device)
            tokens = window_tokens(corpus, batch, steps)
            sentence_end = corpus.is_sentence_end(tokens)
            inputs = torch.where(sentence_end,
                                 torch.full_like(tokens, EOSP), tokens)
            h = model(inputs).float()

            not_pad = (inputs != PAD).float()
            mean_state = ((h * not_pad[..., None]).sum(1)
                          / not_pad.sum(1, keepdim=True).clamp(min=1))
            punct = F.softmax(model.punct(h).float(), -1)
            question = torch.sigmoid(model.quest(h).float()).squeeze(-1)
            end = sentence_end.float()
            word = corpus.is_word(tokens).float()
            nrc = context_nrc(model, corpus, inputs, tokens, word > 0)

            row_pos = batch[:, 0].cpu().numpy()
            weight = batch[:, 2].float().clamp(min=1)

            _add(acc, 'tm', row_pos, mean_state * weight[:, None])
            _add(acc, 'tc', row_pos, h[:, 0] * weight[:, None])
            _add(acc, 'w', row_pos, weight)
            _add(acc, 'pexcl', row_pos, (punct[..., 1] * end).sum(1))
            _add(acc, 'pell', row_pos, (punct[..., 3] * end).sum(1))
            _add(acc, 'pq', row_pos, (question * end).sum(1))
            _add(acc, 'neos', row_pos, end.sum(1))
            _add(acc, 'nw', row_pos, word.sum(1))
            for j, key in enumerate(('cV', 'cA', 'cD')):
                _add(acc, key, row_pos, (nrc[..., j] * word).sum(1))
    return acc


def _add(acc, key, row_pos, value):
    """Add per-window ``value`` into the row accumulator ``acc[key]``."""
    np.add.at(acc[key], row_pos, value.double().cpu().numpy())


def to_frame(acc, ids, d):
    """Turn accumulated sums into the per-row feature table."""
    out = {'id': ids}
    for j in range(d):
        out[f'tm_{j}'] = acc['tm'][:, j] / acc['w']
        out[f'tc_{j}'] = acc['tc'][:, j] / acc['w']
    ends = np.maximum(acc['neos'], 1)
    words = np.maximum(acc['nw'], 1)
    out.update(tok_pexcl=acc['pexcl'] / ends, tok_pq=acc['pq'] / ends,
               tok_pell=acc['pell'] / ends, tok_cV=acc['cV'] / words,
               tok_cA=acc['cA'] / words, tok_cD=acc['cD'] / words,
               tok_pexcl_sum=acc['pexcl'], tok_neos=acc['neos'])
    return pd.DataFrame(out)


def main():
    """Command-line entry point."""
    options = parse_args()
    train_args, corpus, model = load_model(options)
    rows = select_rows(corpus, options)
    acc = extract(model, corpus, rows, train_args.d, train_args.seq - 1)
    features = to_frame(acc, corpus.meta.id.values[rows], train_args.d)

    suffix = ('_all' if options.all else '') + ('_ids' if options.ids else '')
    output = Path(train_args.dir) / f'tokfeat_{options.tag}{suffix}.parquet'
    features.to_parquet(output)
    print('wrote', len(rows), 'rows')


if __name__ == '__main__':
    main()
