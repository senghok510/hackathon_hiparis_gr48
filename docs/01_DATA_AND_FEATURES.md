# Corpus and feature interpretation

## Prediction task and resources

The task is to predict excerpt-level **Valence** and **Arousal**, each in [0,1], for English and French parliamentary speech. The target columns are `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`. Their names suggest chunk aggregation, but the organizers' exact chunk definition, scoring model and weighting rule are unknown. Our chunk experiments are alternatives, not reconstructions of that hidden process.

The supplied TRAIN partition has **869,896 rows** and TEST has **372,812**, for **1,242,708 excerpts**. The four `source` values are `assemblee`, `senat`, `uk_commons` and `us_congress`. French-origin and English-origin rows each total 621,354 across TRAIN and TEST. Text is in `clean_text`; metadata also includes `id`, `date` and `source`. The package includes the raw TRAIN/TEST files, not the unused 438,394-row Italy corpus.

No official sentiment labels accompany TRAIN. There are three distinct supervision resources:

1. **Linguistic pseudo-targets** derived from supplied lexicon, punctuation, rhetorical and contextual features. These train feature-based students and Ashot's experts.
2. **622 annotation rows**, used to fit the final Ridge/LightGBM blend. The team identifies these as human annotations. They contain 580 distinct normalized texts, labels on a 0.1 grid, and approximately balanced source coverage. An earlier claim of proxy-file identity is unverified and is not treated as label provenance.
3. **3,728 mock TEST targets**, used for primary local evaluation only. They contain 3,446 normalized-text groups. The corresponding rescaled file is the only target used by the package's comparative evaluation command.

The older `sample_x_test.csv` and `sample_x_test_with_proxy.csv` names are misleading: those 10,000 IDs belong to the main TRAIN partition. They are not the 3,728-row mock TEST set. Older research also used a roughly 15,000-row proxy pool for exploratory diagnostics and some historical supervised models. That history must not be confused with the final manual-annotation training route.

## Feature families

The supplied CSVs have **214 numeric features**. The dictionary describes **342** after including two 64-dimensional TF-IDF/SVD families that were missing from the actual CSVs. There is no family C. The exact ordered column lists are provided in `configs/feature_families.json`.

| Family | Dimensions | Meaning and use |
| --- | ---: | --- |
| A | 29 | Surface properties: lengths, word diversity, capitalization, punctuation and some cues overlapping other families |
| B | 32 | NRC VAD statistics and coverage/hit information, computed on an English text view |
| D | 50 | Mean GloVe 6B 50-dimensional word vector |
| E | 64 | Missing word TF-IDF/SVD coordinates, reconstructed by the team |
| F | 37 | Native-language rhetorical densities and transcript/style features |
| G | 38 | English-view rhetorical word-list densities and related positional features |
| H | 28 | Emotional context, local changes, negation/intensifier scope and related sequence summaries |
| I | 64 | Missing character TF-IDF/SVD coordinates, reconstructed by the team |

Family A is not merely metadata: it can encode substantial information about speaking style and emotional activation. Family F contains two kinds of feature: lexical/rhetorical category fractions and structural features such as terminal punctuation, bracketed content, character properties and positional punctuation. Family G resembles the lexical part of F but uses the English text view and adds categories such as thanks or cooperation.

B and H are related: many H features reuse the NRC lexicon within local contexts. A, F and G also overlap through punctuation and rhetoric. Consequently the views used in cross-family learning are not statistically independent. Removing a teacher's own family reduces direct circularity without eliminating shared information.

The original informal [Feature families explanation](original_explainers/Feature%20families.md) is preserved, including its exploratory language. The description here corrects two potentially misleading readings: supplied NRC features are on [0,1] after conversion, and the missing E/I coordinates have been reconstructed in several different bases rather than recovered uniquely.

## Reconstructed NRC and GloVe preprocessing

For English rows, the NRC recipe uses **NRC VAD v2.1**, including multiword expressions. Lexicon scores in [-1,1] are converted to [0,1] with `(x+1)/2`. Tokenization separates Unicode-letter runs and nonspace nonletter characters. Punctuation blocks multiword matching. Longest matches are preferred, and an n-word expression contributes n repeated copies of its score. Means, population SDs, extrema, medians, quantiles, threshold fractions and distance from neutral are then computed. The supplied 32 NRC columns were reproduced within 2e-6 on all 5,059 English rows in the original 10,000-row sample. The complete recipe and script are preserved in `original_explainers/NRC_VAD_procedure.md` and `archive/feature_reconstruction/`.

GloVe means use **GloVe 6B 50d**, lowercase Unicode-letter tokens matching `[^\W\d_]+`, punctuation/apostrophe/hyphen splitting, repeated-token weighting, and the arithmetic mean over in-vocabulary tokens. No known tokens produces zero. The original tests reproduced all checked English rows. Short French texts strongly support translation through opus-mt, but exact agreement on short cases does not establish identical translations for long excerpts. See `original_explainers/GLOVE_procedure.md` and the more extensive translation work in the next chapter.

Distinguish three resources: the **supplied GloVe means are 50d**, the team's scratch token transformer uses a **frozen GloVe-300 lookup**, and the separate Codex pooling study uses **GloVe-50 token inputs**. These are different representations.

## Data insights that affected the methods

**Transcript conventions differ across parliaments.** Exclamation marks occur in roughly 23% of French-origin rows but only about 0.2–0.3% of UK/US rows in the earlier SSL audit. Exclamation fraction can therefore be an excellent French activation cue while being nearly unavailable in English transcripts. A pooled correlation may combine source composition with emotional variation. Punctuation restoration and cross-view students were designed partly to infer untranscribed activation cues from other evidence.

**Procedural speech is common and lexically misleading.** Words such as “honourable,” formulaic politeness and routine voting language can have positive lexical associations without expressing positive excerpt-level emotion. The team's rules and native SVD procedure component distinguish formulaic floor-management language from argued speech. This is a linguistic hypothesis supported by examples, not a causal account of emotion.

**Lexical affect differs from contextual affect.** NRC means ignore much of negation, rhetorical stance, discourse function and how emotion is distributed within an excerpt. Denosing lexical targets through semantic or textual views can help, but reproducing a pseudo-target well does not guarantee good V/A predictions.

**Repeated texts require care.** Exact normalized duplicates occur within the annotated and mock sets. Ashot groups normalized texts before its fit/reference split, and the integration uncertainty estimates resample entire text groups. The original final manual blend uses shuffled row-level KFold, so duplicates can make its internal CV optimistic. Independently checked manual/proxy TEST overlap is zero by ID and by identical normalized text; this does not audit near duplicates, speakers or sessions.

**Commons remains difficult.** In the calibrated mock, the final annotated blend's A CCC is about 0.706 for Commons versus 0.849, 0.874 and 0.889 for Assemblée, Sénat and Congress. Ashot's experts are weaker in Commons. The best model on the hidden scorer nevertheless differs from the best proxy model, so source diagnostics should guide interpretation and annotation priorities without being treated as hidden-test labels.

**Moments and shape are different.** Matching global mean/SD is essential for CCC. It does not determine nonlinear score spacing or guarantee that the proxy agrees with the hidden scorer. The identity/tanh leaderboard reversal is the clearest example in this project.
