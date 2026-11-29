# Reproducing the `nrc_*` features

These steps reproduce all 32 `nrc_*` columns exactly (|diff| ≤ 2e-6) for all 5059 English rows (`uk_commons`, `us_congress`) of `sample_x_test.csv`.

**Lexicon.** NRC VAD **v2.1** (`NRC-VAD-Lexicon-v2.1.txt`, from <https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip>), including its multi-word expressions (MWEs). Rescale every score from [-1, 1] to [0, 1] with `(x + 1) / 2`. No polarity threshold is applied: neutral terms (0.5) are kept.

**Tokenization.** Lowercase the text. A token is either a run of Unicode letters or any single other non-space character (punctuation, hyphen, apostrophe, digit). Only letter tokens count as words. The other tokens act as barriers, so an MWE never matches across them: `short-term` is scored as `short` + `term`, and `friend's` becomes `friend` + `s`.

**Matching.** Scan left to right, trying the longest entry first (3, then 2, then 1 tokens). A matched *n*-word MWE adds its score *n* times (once per word it covers), and its words are not looked up individually. Example: in `Will the hon. Lady give way?` the hits are `will` 0.698, `lady` 0.854 and `give way` 0.567 ×2. The unigram `way` (0.48) is never used.

**Statistics.** Computed per dimension (V, A, D) over the hit scores:
- `mean`, `min`, `max`, `median`
- `std`: population std (ddof = 0)
- `q10`, `q90`: linear-interpolation quantiles (numpy default)
- `fraction_below_040` = share of scores `< 0.4`, `fraction_above_060` = share `> 0.6` (both strict)
- `mean_abs_neutral` = mean of `|x − 0.5|`

Plus:
- `nrc_hit_count_log` = `log1p(hits)`
- `nrc_word_coverage` = `hits / words`

If a text has no hits, every stat is 0.5, except `std`, the fractions and `mean_abs_neutral`, which are 0.

**Not verified:** the French sources (`assemblee`, `senat`).

## Script (standard library only)

```python
"""NRC VAD v2.1 features, standard library only.
Usage: python nrc_min.py NRC-VAD-Lexicon-v2.1.txt "some text" """
import math, re, statistics, sys

TOKEN = re.compile(r"[^\W\d_]+|\S")  # letter runs; any other non-space char is a barrier token


def load_lexicon(path):
    lex = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            term, *vad = line.rstrip("\n").split("\t")
            lex[tuple(term.split(" "))] = [(float(x) + 1) / 2 for x in vad]  # [-1,1] -> [0,1]
    return lex


def quantile(xs, q):  # numpy's default (linear) method
    xs = sorted(xs); h = (len(xs) - 1) * q; lo = math.floor(h)
    return xs[lo] + (h - lo) * (xs[min(lo + 1, len(xs) - 1)] - xs[lo])


def nrc_features(text, lex, max_n=3):
    toks = TOKEN.findall(text.lower())
    n_words = sum(t.isalpha() for t in toks)
    hits, i = [], 0
    while i < len(toks):  # greedy longest match, MWE score counted once per covered word
        for n in range(min(max_n, len(toks) - i), 0, -1):
            if tuple(toks[i:i + n]) in lex:
                hits += [lex[tuple(toks[i:i + n])]] * n; i += n; break
        else:
            i += 1
    out = {"nrc_hit_count_log": math.log1p(len(hits)),
           "nrc_word_coverage": len(hits) / n_words if n_words else 0.0}
    for j, d in enumerate("VAD"):
        x = [h[j] for h in hits] or [0.5]  # no hits -> neutral 0.5 everywhere
        p = f"nrc_{d}_"
        out.update({
            p + "mean": statistics.fmean(x), p + "std": statistics.pstdev(x),
            p + "min": min(x), p + "max": max(x), p + "median": statistics.median(x),
            p + "q10": quantile(x, 0.1), p + "q90": quantile(x, 0.9),
            p + "fraction_below_040": sum(v < 0.4 for v in x) / len(x),
            p + "fraction_above_060": sum(v > 0.6 for v in x) / len(x),
            p + "mean_abs_neutral": statistics.fmean(abs(v - 0.5) for v in x),
        })
    return out


if __name__ == "__main__":
    for k, v in nrc_features(sys.argv[2], load_lexicon(sys.argv[1])).items():
        print(f"{k}\t{v:.6f}")
```
