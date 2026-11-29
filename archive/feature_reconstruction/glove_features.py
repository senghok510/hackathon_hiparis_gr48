"""Reproduce the `glove_mean_00..49` columns of the Hi!ckathon data.

Empirically reverse-engineered on sample_x_test.csv:
  * English (uk_commons, us_congress): 5059/5059 rows match exactly (|diff| < 1e-5, float32 rounding).
  * French (assemblee, senat): the text is first machine-translated to English, sentence-level, with
    Helsinki-NLP/opus-mt-fr-en (MarianMT, default generation settings). It is NOT word-per-word.
    2166/2168 short French rows (<= 60 chars) match exactly; longer ones are unverified.

Recipe:
  * Embeddings: GloVe 6B, 50d (glove.6B.50d.txt, Wikipedia 2014 + Gigaword 5, 400k uncased vocab).
    https://nlp.stanford.edu/data/glove.6B.zip  (mirror: huggingface.co/stanfordnlp/glove)
  * Lowercase, then tokens = runs of Unicode letters: regex [^\\W\\d_]+ . Digits, underscores,
    punctuation, apostrophes and hyphens are separators ("don't" -> don + t, "short-term" -> short + term).
  * Keep tokens present in the GloVe vocab (duplicates count every time); output their arithmetic mean.
  * No known token -> zero vector.

Usage:
  python glove_features.py glove.6B.50d.txt data.csv --check          # English rows vs existing columns
  python glove_features.py glove.6B.50d.txt data.csv --translate --check --all-sources
      # also French rows, translated with opus-mt-fr-en (needs torch + transformers + sentencepiece)
  python glove_features.py glove.6B.50d.txt data.csv -o out.csv       # write id + glove_mean_* columns
"""
import argparse
import csv
import re
import sys

import numpy as np

TOKEN_RE = re.compile(r"[^\W\d_]+")
ENGLISH_SOURCES = {"uk_commons", "us_congress"}
FRENCH_SOURCES = {"assemblee", "senat"}
COLS = [f"glove_mean_{i:02d}" for i in range(50)]


def load_glove(path):
    g = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, *v = line.rstrip("\n").split(" ")
            g[w] = np.asarray(v, dtype=np.float64)
    return g


def glove_mean(text, g):
    vecs = [g[w] for w in TOKEN_RE.findall(text.lower()) if w in g]
    return np.mean(vecs, axis=0) if vecs else np.zeros(50)


class Translator:
    """French -> English, the way the organisers did it (sentence-level MarianMT)."""

    def __init__(self, name="Helsinki-NLP/opus-mt-fr-en", batch_size=16):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        self.torch, self.bs = torch, batch_size
        self.tok = MarianTokenizer.from_pretrained(name)
        self.model = MarianMTModel.from_pretrained(name).eval()

    def __call__(self, texts):
        out = []
        for i in range(0, len(texts), self.bs):
            b = self.tok(texts[i:i + self.bs], return_tensors="pt", padding=True, truncation=True)
            with self.torch.no_grad():
                ids = self.model.generate(**b)
            out += self.tok.batch_decode(ids, skip_special_tokens=True)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("glove", help="path to glove.6B.50d.txt")
    ap.add_argument("csv", help="input CSV with id, clean_text, source columns")
    ap.add_argument("--check", action="store_true", help="compare with the glove_mean_* columns in the CSV")
    ap.add_argument("-o", "--output", help="write id + recomputed glove_mean_* columns here")
    ap.add_argument("--all-sources", action="store_true", help="include French sources")
    ap.add_argument("--translate", action="store_true", help="translate French rows with opus-mt-fr-en first")
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    csv.field_size_limit(sys.maxsize)
    g = load_glove(args.glove)
    with open(args.csv, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if args.all_sources or r["source"] in ENGLISH_SOURCES]

    if args.translate:
        fr = sorted({r["clean_text"] for r in rows if r["source"] in FRENCH_SOURCES}, key=len)
        en = dict(zip(fr, Translator()(fr)))
        for r in rows:
            if r["source"] in FRENCH_SOURCES:
                r["clean_text"] = en[r["clean_text"]]

    stats = {}
    writer = None
    for r in rows:
        v = glove_mean(r["clean_text"], g)
        if args.check:
            err = np.abs(v - np.array([float(r[c]) for c in COLS])).max()
            n, ok = stats.get(r["source"], (0, 0))
            stats[r["source"]] = (n + 1, ok + (err <= args.tol))
        if args.output:
            if writer is None:
                out_f = open(args.output, "w", encoding="utf-8", newline="")
                writer = csv.writer(out_f)
                writer.writerow(["id", *COLS])
            writer.writerow([r["id"], *(f"{x:.9g}" for x in v)])
    for src, (n, ok) in sorted(stats.items()):
        print(f"{src:12s} exact match on all glove_mean_* columns: {ok}/{n}")
    if writer is not None:
        out_f.close()


if __name__ == "__main__":
    main()
