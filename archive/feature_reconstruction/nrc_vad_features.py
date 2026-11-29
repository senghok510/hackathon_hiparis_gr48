"""Reproduce the `nrc_*` columns of the Hi!ckathon data from the NRC VAD Lexicon.

Empirically reverse-engineered: matches 5059/5059 English rows (uk_commons + us_congress)
of sample_x_test.csv exactly (|diff| <= 2e-6, i.e. float32 rounding) on all 32 nrc_* columns.

Recipe:
  * Lexicon: NRC VAD **v2.1** (NRC-VAD-Lexicon-v2.1.txt, unigrams + multi-word expressions),
    rescaled from [-1, 1] to [0, 1] via (x + 1) / 2. No polarity threshold / filtering:
    neutral terms (0.5) are kept.
  * Tokenize lowercased text into runs of Unicode letters, and every other non-space
    character as its own token (punctuation, hyphens, apostrophes, digits). Only letter-run
    tokens count as words; the others just act as barriers, so MWEs never span punctuation
    ("short-term" is short + term, "in, for" is not the MWE "in for", "friend's" is friend + s).
  * Greedy left-to-right longest match (3-, then 2-, then 1-gram). A matched n-word MWE
    contributes its score n times (once per covered word).
  * Stats over the matched scores: population std, numpy linear quantiles,
    fraction_below_040 = mean(x < 0.4), fraction_above_060 = mean(x > 0.6) (strict),
    mean_abs_neutral = mean(|x - 0.5|). No hits means every stat is 0.5 except std, the
    fractions and mean_abs_neutral, which are 0.
  * nrc_hit_count_log = log1p(hits), nrc_word_coverage = hits / n_words.

Lexicon: https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip

Usage:
  python nrc_vad_features.py LEXICON.txt data.csv --check   # compare against existing columns
  python nrc_vad_features.py LEXICON.txt data.csv -o out.csv  # write id + recomputed nrc_* columns
"""
import argparse
import csv
import math
import re
import sys

import numpy as np

TOKEN_RE = re.compile(r"[^\W\d_]+|\S")
DIMS = "VAD"
ENGLISH_SOURCES = {"uk_commons", "us_congress"}


def load_lexicon(path):
    lex = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # header: term valence arousal dominance
        for line in f:
            term, v, a, d = line.rstrip("\n").split("\t")
            lex[tuple(term.split(" "))] = (np.array([float(v), float(a), float(d)]) + 1) / 2
    return lex, max(len(k) for k in lex)


def nrc_features(text, lex, max_n):
    toks = TOKEN_RE.findall(text.lower())
    n_words = sum(t.isalpha() for t in toks)
    vals, i = [], 0
    while i < len(toks):
        for n in range(min(max_n, len(toks) - i), 0, -1):
            key = tuple(toks[i:i + n])
            if key in lex:
                vals.extend([lex[key]] * n)
                i += n
                break
        else:
            i += 1
    out = {
        "nrc_hit_count_log": math.log1p(len(vals)),
        "nrc_word_coverage": len(vals) / n_words if n_words else 0.0,
    }
    X = np.array(vals) if vals else None
    for j, c in enumerate(DIMS):
        p = f"nrc_{c}_"
        if X is None:
            out.update({p + k: 0.5 for k in ("mean", "min", "max", "median", "q10", "q90")})
            out.update({p + k: 0.0 for k in ("std", "fraction_below_040", "fraction_above_060", "mean_abs_neutral")})
            continue
        x = X[:, j]
        out.update({
            p + "mean": x.mean(), p + "std": x.std(), p + "min": x.min(), p + "max": x.max(),
            p + "median": np.median(x), p + "q10": np.quantile(x, 0.1), p + "q90": np.quantile(x, 0.9),
            p + "fraction_below_040": (x < 0.4).mean(), p + "fraction_above_060": (x > 0.6).mean(),
            p + "mean_abs_neutral": np.abs(x - 0.5).mean(),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lexicon", help="path to NRC-VAD-Lexicon-v2.1.txt")
    ap.add_argument("csv", help="input CSV with id, clean_text, source columns")
    ap.add_argument("--check", action="store_true", help="compare with the nrc_* columns already in the CSV")
    ap.add_argument("-o", "--output", help="write id + recomputed nrc_* columns here")
    ap.add_argument("--all-sources", action="store_true", help="include French sources (not validated)")
    ap.add_argument("--tol", type=float, default=2e-6)
    args = ap.parse_args()

    csv.field_size_limit(sys.maxsize)
    lex, max_n = load_lexicon(args.lexicon)
    writer = None
    n = n_ok = 0
    with open(args.csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not args.all_sources and row["source"] not in ENGLISH_SOURCES:
                continue
            feats = nrc_features(row["clean_text"], lex, max_n)
            n += 1
            if args.check:
                bad = {k: (v, row[k]) for k, v in feats.items() if abs(v - float(row[k])) > args.tol}
                n_ok += not bad
                if bad and n - n_ok <= 5:
                    print(f"MISMATCH id={row['id']}: {dict(list(bad.items())[:4])}")
            if args.output:
                if writer is None:
                    out_f = open(args.output, "w", encoding="utf-8", newline="")
                    writer = csv.DictWriter(out_f, fieldnames=["id", *feats])
                    writer.writeheader()
                writer.writerow({"id": row["id"], **feats})
    if args.check:
        print(f"exact match on all nrc_* columns: {n_ok}/{n} rows")
    if writer is not None:
        out_f.close()


if __name__ == "__main__":
    main()
