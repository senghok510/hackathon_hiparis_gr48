# French → English translation and TF-IDF + SVD pipeline

This pipeline rebuilds the 128 columns that the feature dictionary describes but the data files lack:
- `tfidf_svd_00..63`: word 1–2-gram TF-IDF, reduced to 64 dimensions with SVD;
- `char_tfidf_svd_00..63`: character 3–5-gram TF-IDF, reduced the same way.

Both are fit on the 869,896 training rows' `text_en`. For UK/US rows that is the original text; for French rows it is an English translation made with `Helsinki-NLP/opus-mt-fr-en`.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `prepare_inputs.py` | laptop | Builds the upload files from the challenge CSVs |
| `probes/regex_probe.py` | laptop | Finds the word tokenizer behind the organizers' `en_*` features |
| `probes/tr_probe.py` | GPU | Translates 600 French rows four ways |
| `probes/tr_probe2.py` | GPU | Tries chunk budgets (words or tokens) on long texts |
| `probes/score_probe.py` | laptop | Scores translation variants against the provided `en_*` features |
| `tr_full_ct2.py` | GPU | Production translation with CTranslate2; resumable shards |
| `build_text_en.py` | GPU | Assembles `text_en` for all 1,242,708 train+test rows |
| `tfidf_svd.py` | GPU box CPU | Fits both families on train, transforms test, saves the vectorizers |
| `run_tfidf.sh` | GPU | Chains `build_text_en.py`, both fits in parallel, and the merge |
| `verify_translation.py` | laptop | Checks the final translation against the organizers' features |

## Environment

- **GPU box:** vast.ai RTX 4070 Ti SUPER, driver CUDA 13.0, Python 3.12 in `/venv/main`.
- **Packages:** `uv pip install torch transformers sentencepiece sacremoses ctranslate2 pandas pyarrow scikit-learn`. This gave torch 2.15 (cu132), transformers 5.24 and ctranslate2 4.9.1.
- **cuBLAS:** ctranslate2 4.9.1 needs CUDA 12's `libcublas.so.12`, which comes with the venv's nvidia wheels:
  `export LD_LIBRARY_PATH=/venv/main/lib/python3.12/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH`
- **Model conversion (once):** `ct2-transformers-converter --model Helsinki-NLP/opus-mt-fr-en --output_dir /workspace/hick/opus_ct2 --quantization float16`. The translator still runs with `compute_type=float32`.
- **Paths:** the box scripts expect `/workspace/hick/tr/` (inputs, logs, outputs) and `/workspace/hick/opus_ct2`. Edit `T`/`CT2` if you move them.
- **Long jobs:** use `setsid nohup … &` so dropped SSH sessions don't kill them.

## Steps

1. **Prepare** (laptop): `python prepare_inputs.py 'Hi!ckathon-Challenge' <out>`.
   - Output: 621,354 French rows, 435,363 of them unique, plus 621,354 English rows.
   - Upload the outputs with `rsync -a --partial` (the laptop uploads at about 100 KB/s).
2. **Probe** (optional; shows why the settings below were chosen): `tr_probe.py`, `tr_probe2.py`, then `score_probe.py probe_rows.parquet <probe_out>` locally.
3. **Translate:** `python tr_full_ct2.py fr_unique.parquet full_f32 float32 256` → `full_f32/translated.parquet` (`text`, `text_en`). Re-running skips shards already written.
4. **TF-IDF:** `./run_tfidf.sh`. It writes `text_en_all.parquet`, `svd_word.parquet`, `svd_char.parquet`, `tfidf_svd_all.parquet` and `models/`.
5. **Verify** (laptop): `python verify_translation.py 'Hi!ckathon-Challenge/sample_x_test.csv' text_en_french_rows.parquet`.

## How the organizers' translation was matched

**Tokenizer.** The casefolded regex `[^\W\d_]+(?:[-'][^\W\d_]+)*` reproduces `en_word_bigram_repetition` on 100% of English rows, so a feature recomputed on a candidate translation matches theirs only if the translations agree.

**Translation setup.** Match rate on 600 French rows of at least 8 words:

| Setup | Exact match |
|---|---|
| per sentence, greedy | 0.51 |
| per sentence, beam 4 | 0.54 |
| whole text, greedy | 0.54 |
| whole text, beam 4 (model default) | 0.84, but 0.00 above 200 words |
| **sentence packs ≤ 256 tokens, beam 4, CT2 float32** | **0.90** |
| same, CT2 float16 / int8_float16 | 0.80 / 0.63 |

**Recipe.**
1. Split each text after `.`, `!`, `?` or `…` followed by whitespace.
2. Pack whole sentences greedily into chunks of at most 256 Marian tokens, counting `</s>`. A single sentence over the budget stays one chunk, truncated at 512 tokens.
3. Translate each unique chunk with beam 4 and `max_decoding_length=512`.
4. Join the chunk translations with single spaces.

The chunk-size probe on texts over 100 words picked 256 tokens: 0.72 match, against 0.70 for 200 words, 0.52 for 384 tokens and 0.34 for 200 tokens. Remaining mismatches grow with length, which fits beam-search noise rather than a different rule.

**Full-run fidelity.** On all 4,941 French rows of `sample_x_test.csv`, the full run matches the bigram feature exactly for 93.1% of rows and the `I`/`me` density for 94.6%:

| Words | ≤ 8 | 8–20 | 20–50 | 50–100 | 100–200 | > 200 |
|---|---|---|---|---|---|---|
| Exact match | 99.9% | 99.4% | 96.8% | 91.0% | 80.5% | 53.1% |

## TF-IDF + SVD settings (from the feature dictionary)

| | word (`tfidf_svd`) | char (`char_tfidf_svd`) |
|---|---|---|
| analyzer | word, sklearn default token pattern | `char_wb` (**assumed**: the dictionary does not say) |
| n-grams | 1–2 | 3–5 |
| max_features | 30,000 | 50,000 |
| min_df / max_df | 3 / 0.98 | 4 / 0.98 |
| other | lowercase, sublinear TF, smoothed IDF, L2 | same, plus `strip_accents='unicode'` |
| SVD | `TruncatedSVD(64, n_iter=5, random_state=2026)` | same |
| variance explained | 20.1% | 23.5% |
| time on box | 3.6 min | 12.9 min |

The vectorizer's `stop_words_` (millions of pruned n-grams) is dropped before saving; `transform` doesn't need it.

## Outputs (on the laptop)

- `work/cache/translation/text_en_french_rows.parquet`: `id, split, source, text_en` for all French rows (50 MB).
- `work/cache/tfidf_svd/svd_word.parquet`, `svd_char.parquet`: `id` plus 64 coordinates each, for all 1,242,708 rows.
- `work/cache/tfidf_svd/models/`, for each family:
  - `<family>.joblib`: `(TfidfVectorizer, TruncatedSVD)`. Use `vec, svd = joblib.load(p); svd.transform(vec.transform(texts))`.
  - `<family>_vocab.parquet`: the plain dictionary (`col`, `term`, `idf`).
  - `<family>_svd.npz`: `components` (64 × vocabulary), `explained_variance_ratio`, `singular_values`.

## Timings

Install ~40 min (slow box downloads); translation 80 min (482,879 unique chunks); text assembly and both fits ~15 min.

## Caveats

- **Fidelity:** about 7% of French rows, mostly long ones, differ from the organizers' translation, so their TF-IDF coordinates are close but not identical.
- **Component signs:** SVD signs and order could differ from the organizers' version. Train and test are consistent within our files.
- **Character analyzer:** if the organizers used `char`, not `char_wb`, the char family differs; the word family doesn't.
- **Rules:** translation uses a pretrained MT model. Check with the organizers whether that is allowed in the submitted pipeline, given the "nothing beyond GloVe/word2vec" policy.
