# Translation and TF IDF SVD reconstruction

## Why the pipeline exists

The feature dictionary specifies word and character TF-IDF/SVD families E and I, but those 128 columns are absent from the supplied CSVs. The team reconstructed both. Many supplied English-view features, including GloVe/NRC and rhetorical summaries, also appeared to use translations of the French excerpts. Recovering a similar English view improved consistency between the supplied features and the newly built text representations.

This work produced a plausible reconstruction of the organizers' preprocessing. It did not recover their exact translation output or original SVD basis. The missing coordinate vectors therefore cannot be called the organizers' features.

## Translation investigation

The team first decoded the tokenizer behind `en_word_bigram_repetition`. Casefolding and the regex `[^\W\d_]+(?:[-'][^\W\d_]+)*` reproduced that feature for all English rows checked. It then became a fingerprint for comparing candidate French translations with the supplied English-view feature. Agreement of a fingerprint supports fidelity but is weaker than equality of the complete translated text.

Short-phrase GloVe reconstruction strongly suggested **Helsinki-NLP/opus-mt-fr-en**, a Marian machine-translation model. The tests then varied translation granularity, beam search, chunk budgets and CTranslate2 numerical precision. The production choice was **sentence packs with a nominal budget of 256 Marian tokens**, beam 4, CTranslate2 float32 computation and maximum decoding length 512.

| Probe setting | Approximate exact fingerprint agreement on 600 French rows |
| --- | ---: |
| Sentence by sentence, greedy | 0.51 |
| Sentence by sentence, beam 4 | 0.54 |
| Whole text, greedy | 0.54 |
| Whole text, beam 4 | 0.84 overall, failing on the longest group |
| Sentence packs, 256 tokens, CT2 float32 | 0.90 |
| Same packs, CT2 float16 / int8_float16 | 0.80 / 0.63 |

The production implementation splits after `.`, `!`, `?` or `…` followed by whitespace. It greedily packs complete sentences, counting each sentence tokenizer result including its ending token in the cumulative budget. It leaves an overlong single sentence as a chunk and truncates tokenization at 512 tokens. That exact code behavior is more precise than saying every final concatenated chunk has exactly at most 256 tokens. Chunks are deduplicated, translated in resumable shards, and reassembled with spaces.

There are **621,354 French rows**, **435,363 unique French texts**, and **482,879 unique translation chunks** in the historical full run. The original report records about 80 minutes for translation on the training instance. This is a historical runtime, not a benchmark of a new run in this package.

On the 4,941 French rows in the original sample, the final translation matched the bigram fingerprint for **93.1%** and the `I`/`me` density for **94.6%**. Bigram agreement declines with length: approximately 99.9% at ≤8 words, 99.4% at 8–20, 96.8% at 20–50, 91.0% at 50–100, 80.5% at 100–200, and 53.1% above 200 words. This supports the model/chunking hypothesis while showing incomplete long-text reproduction. The actual authors' translation system remains an inference.

The original production scripts, precision/chunking probes and full explanation are in `archive/team/work/translation_tfidf_pipeline/`. The original GloVe note's simpler “sentence by sentence” explanation predates this broader chunking work. The later sentence-pack account should be used in the paper.

## Reconstructed English view

For UK and US rows, `text_en` is the supplied native `clean_text`. For French rows, it is the saved translation map in `data/features/text_en_french_rows.parquet`. The portable `src/build_text_en.py` joins by unique ID and places English-origin rows before French-origin rows, matching the historical assembly order. This preserves the input order used when the team fitted the reconstructed basis.

The package includes the saved translations, so no translation API or pretrained MT model is invoked during final-head retraining or replay. The historical generation of those translations did use a pretrained MT model. It is a separate preprocessing dependency and should be disclosed when describing the complete route. Ashot's reconstructed E/I views use native text and need no additional translation model, although the supplied numeric GloVe/NRC/English-view features still inherit the data authors' English representation.

## Team word and character representations

Both vectorizers fit **pooled TRAIN text only**, then transform TEST with the fitted vocabulary, IDF and projection. The term weighting uses sublinear TF, smoothed IDF and L2 normalization. No sentiment labels fit either representation.

| Parameter | Word family E | Character family I |
| --- | --- | --- |
| Analyzer | `word`, sklearn default word token pattern | `char_wb` |
| N-grams | 1–2 | 3–5 |
| Maximum terms | 30,000 | 50,000 |
| `min_df` | 3 | 4 |
| `max_df` | 0.98 | 0.98 |
| Lowercase | yes | yes |
| Accent stripping | default | Unicode |
| SVD dimensions | 64 | 64 |
| SVD iterations / seed | 5 / 2026 | 5 / 2026 |
| Reported explained variance | about 20.1% | about 23.5% |

`char_wb` is an explicit implementation assumption: the dictionary does not establish whether character n-grams should cross word boundaries. Explained variance measures representation of the TF-IDF matrix, not emotional accuracy. Coordinate signs and order are properties of the fitted basis; equal coordinate names do not imply interchangeable features.

The saved models are in `models/translated_tfidf_svd/`. Each has a `(TfidfVectorizer, TruncatedSVD)` joblib object plus a plain vocabulary/IDF Parquet file and an NPZ containing components, explained-variance ratios and singular values. The original large pruned `stop_words_` set was dropped before saving because transform does not need it.

Portable reconstruction commands:

```bash
python src/build_text_en.py --output outputs/text_en_all.parquet
python src/rebuild_tfidf_svd.py outputs/text_en_all.parquet outputs/svd_word.parquet outputs/svd_models --only tfidf_svd --jobs 2
python src/rebuild_tfidf_svd.py outputs/text_en_all.parquet outputs/svd_char.parquet outputs/svd_models --only char_tfidf_svd --jobs 2
```

Refitting SVD under a different sklearn/BLAS environment can change coordinates. The final-head feature exports and fitted models are included, so exact prediction reproduction does not require a new SVD fit. The history reports approximately 3.6 and 12.9 minutes for the two fits on its instance; those are not current-machine promises.

## Three distinct SVD uses

1. **Team translated E/I:** 64 word + 64 character coordinates, on reconstructed TRAIN English text, with the table above.
2. **Team native procedure view:** separate French and English word TF-IDF spaces, 32-dimensional SVD, fitted on unique TRAIN texts. An axis is selected by its association with a procedural regex density and oriented toward argued speech. Language-specific rank maps align its scores using the regex reference. It is one engineered indicator, not the 128-coordinate family above.
3. **Ashot native E/I:** native bilingual `clean_text`, word 1–2 grams up to 30,000 terms and ordinary `char` 3–5 grams up to 50,000, `min_df=2`, sublinear TF, 64 SVD axes, five iterations and seed 42. It fits only Ashot's 45,984 fit rows, not all TRAIN.

These spaces are all valid project artifacts but must not be substituted for each other by column name. In particular, Ashot's native `tfidf_svd_02` in reverse analysis is not the historical two-feature model's translated-text axis.
