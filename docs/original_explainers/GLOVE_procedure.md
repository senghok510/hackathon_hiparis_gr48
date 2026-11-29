# Reproducing the `glove_mean_*` features

Verified empirically on `sample_x_test.csv`. Script: [glove_features.py](glove_features.py).

| Source | Rows checked | Exact match (max abs diff < 1e-5) |
|---|---|---|
| `uk_commons` | 2613 | 2613 (100%) |
| `us_congress` | 2446 | 2446 (100%) |
| `assemblee` + `senat`, texts ≤ 60 chars | 2168 | 2166 (99.9%) |
| `assemblee` + `senat`, longer texts | not checked | n/a |

## English

**Embeddings.** GloVe 6B, 50d (`glove.6B.50d.txt`, Wikipedia 2014 + Gigaword 5, 400k lowercase vocab), from <https://nlp.stanford.edu/data/glove.6B.zip> (mirror: `huggingface.co/stanfordnlp/glove`).

**Tokenization.** Lowercase the text. Tokens are runs of Unicode letters: regex `[^\W\d_]+`. Digits, underscores, punctuation, apostrophes and hyphens all split tokens: `don't` becomes `don` + `t`, `short-term` becomes `short` + `term`.

**Averaging.** Keep the tokens found in the GloVe vocab and take the arithmetic mean of their vectors. Every occurrence counts, so this is a token mean, not a mean over distinct words. A text with no known tokens gets the zero vector.

Alternatives I tested, which all match fewer rows: `\w+` (60%), whitespace split (0.1%), `[a-z]+` (99.8%, fails on accented letters), keeping apostrophes inside words (76%).

## French (`assemblee`, `senat`)

French text is **machine-translated to English sentence by sentence (not word-per-word)** with **Helsinki-NLP `opus-mt-fr-en`** (MarianMT, default Hugging Face generation config: 4 beams, max length 512). The English recipe above is then applied to the translation.

Evidence:
- Exact decoding of short rows gives idiomatic phrases that a word dictionary can't produce: `Très bien.` gives "all right", `Bien sûr !` gives "of course", `Ça suffit !` gives "that's enough", `On verra !` gives "we'll see".
- opus-mt reproduces its typical quirks exactly: `Défendu.` → "Defendant.", `En effet.` → "Yes, it is.", `Favourable.` (British spelling), `Pas tous !` → "Not all of them!".
- 2166 of 2168 short French rows match exactly.

The 2 misses:
- `Il n'y a pas eu d'étude d'impact !`: opus-mt gives "…impact **assessment**!", the data says "…impact **study**!" (exactly one word swapped).
- `Retirez-vous l'amendement, madame Buis ?`: differs by more than one word, not resolved.

Greedy decoding gives the same output for both, so the difference is likely a model or library version, or batching/padding during their translation run. Long texts (> 60 chars) were not checked. They may be split or truncated differently because of the 512-token limit.

### About "Google Translate 2022, word-per-word"

This almost certainly refers to the **NRC lexicons' multilingual versions**: NRC VAD v1 and NRC EmoLex include a French column made by translating each English term with Google Translate in August 2022. **That table does not reproduce the data.** It maps `oui` to yaay/yesss/yey, `non` to nada/nay and `bravo` to cheer, whereas the data has "yes", "no" and "bravo". The organisers' features were not built from it.
