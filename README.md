# Hi!ckathon #7: AI & Democracy 🌲

## About the Hi! PARIS Hi!ckathon

The **Hi!ckathon** is a competitive AI and Data Science challenge organized by **Hi! PARIS**, the Center dedicated to data science and AI created by HEC Paris and Institut Polytechnique de Paris and joined by Inria in 2026.

## Our project: Valence & Arousal Prediction in Parliamentary Speech

**Group 48** — predicting the emotional **valence** (negative ↔ positive) and **arousal** (calm ↔ excited) of English and French parliamentary speech excerpts, with no official training labels.

| Target | Best leaderboard CCC | Method |
| --- | :---: | --- |
| Valence | **0.63** | Annotated Ridge/LightGBM head |
| Arousal | **0.69** | Weakly supervised multiview experts |

The two best scores come from **two separately submitted files**. No combined file has been scored.

**Task 2 — live web app:** [AgoraMetrics: Parliamentary Discourse Observatory](https://ashotakopov.github.io/agorametrics/) ([details below](#task-2-agorametrics-web-app)).

---

## Table of contents

0. [About the Hi! PARIS Hi!ckathon](#about-the-hi-paris-hickathon)
1. [The challenge](#the-challenge)
2. [Approach](#approach)
3. [Repository structure](#repository-structure)
4. [Installation](#installation)
5. [Quick start: live run on 10,000 rows](#quick-start-live-run-on-10000-rows)
6. [Reproducing the submissions](#reproducing-the-submissions)
7. [Results](#results)
8. [Evaluation and data notes](#evaluation-and-data-notes)
9. [Task 2: AgoraMetrics web app](#task-2-agorametrics-web-app)
10. [Code quality](#code-quality)

---

## The challenge

Each excerpt comes from one of four parliaments: the French **Assemblée nationale** and **Sénat**, the UK **House of Commons** and the **US Congress**. For every TEST excerpt we predict two continuous scores in [0, 1]:

| Column | Meaning |
| --- | --- |
| `valence_chunks_weighted_mean` | How positive the excerpt is |
| `arousal_chunks_weighted_mean` | How emotionally activated it is |

| Split | Rows | Contents |
| --- | ---: | --- |
| TRAIN | 869,896 | `id`, `clean_text`, `date`, `source` and 214 numeric features. **No sentiment labels.** |
| TEST | 372,812 | Same columns. Predictions are scored on the hidden leaderboard. |

The organisers' numeric features fall into families: surface/punctuation statistics (A), NRC-VAD lexicon statistics (B), GloVe means (D), native-language rhetoric (F), English-view rhetoric (G) and emotional context (H). Two documented TF-IDF/SVD families, word (E) and character (I), were missing from the CSVs, so we rebuilt them from the text.

**Metric.** Lin's concordance correlation coefficient (CCC), computed per target:

$$\mathrm{CCC} = \frac{2\,\mathrm{Cov}(p, y)}{\mathrm{Var}(p) + \mathrm{Var}(y) + (\bar p - \bar y)^2}$$

CCC penalises errors in location and scale as well as in ranking. Every submission is therefore **calibrated** to working target moments (V: mean 0.485, SD 0.081; A: mean 0.518, SD 0.079).

---

## Approach

There are no labels, so we use two complementary routes.

### 1. Weakly supervised multiview experts (best Arousal, 0.69)

```
raw features + text ──► 8 feature "views" (families A B D E F G H I)
                          │
anchor columns ──► weak "teacher" score per family (signed, rank-normalised)
                          │
for each family k:  Ridge expert on view k  ◄── average teacher of the *other* families
                          │
z-score experts ──► average per target ──► calibrate ──► submission
```

- **Teachers** are hand-picked linguistic anchor columns ([configs/ashot_anchors.json](configs/ashot_anchors.json)), such as NRC valence or exclamation density. Each column is rank-transformed, signed (+1/−1) and averaged within its family.
- **Leave-family-out training**: an expert never learns its own family's teacher, which limits circularity.
- **Rank transform**: `FrozenView` maps each feature to its mid-rank, then optionally Gaussianises it ([src/research_next.py](src/research_next.py)).
- Fit/reference rows are split by a hash of the normalised text, so duplicate texts never land on both sides.
- No target labels are used to fit these models.

### 2. Annotated regression head (best Valence, 0.63)

- 622 excerpts annotated with V/A by the team.
- 636 features per excerpt: 372 baseline columns plus 264 features from a small token transformer trained from scratch with self-supervised losses (masked LM, punctuation restoration, masked NRC regression).
- Preprocessing (median imputation, normal quantile transform, scaling) is fitted on feature values only.
- A Ridge and a LightGBM model are blended per target. The weights were chosen by 10-fold CV: V 0.2/0.8, A 0.7/0.3.

---

## Repository structure

```
.
├── src/                        # Pipeline code (entry points)
│   ├── config.py               # Paths, constants, raw-file lookup
│   ├── metrics.py              # Calibration and CCC
│   ├── research_next.py        # FrozenView rank transform
│   ├── train_ashot.py          # Train the multiview experts from raw TRAIN
│   ├── predict_ashot.py        # Raw TEST → views → experts → submission
│   ├── run_pipeline.py         # One-command train + predict demo
│   ├── train_manual_head.py    # Fit the annotated Ridge/LightGBM head
│   ├── predict_manual_head.py  # Predict with the annotated head
│   ├── replay_predictions.py   # Rebuild archived submissions from frozen outputs
│   ├── build_text_en.py        # English text view (with FR→EN translations)
│   ├── rebuild_tfidf_svd.py    # Rebuild the E/I TF-IDF + SVD families
│   ├── prepare_token_data.py   # Tokenise text for the token model
│   └── token_model/            # Self-supervised token transformer (PyTorch)
├── configs/                    # Feature families, anchors, column lists, final settings
├── results/                    # Leaderboard log and CCC tables
├── tools/                      # Package verification and resource 
```

---

## Installation

Requires **Python 3.12–3.14**. CPU only; no GPU is needed.

```bash
git clone <this-repo-url> && cd hackathon_hiparis_gr48
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-core.txt
```

Put the organisers' raw files in `data/raw/` (`.csv` or `.csv.gz`):

```
data/raw/x_train_final.csv
data/raw/x_test_final.csv
```

`requirements-optional.txt` (PyTorch etc.) is needed only to retrain the token model.

---

## Quick start: live run on 10,000 rows

```bash
python src/run_pipeline.py --nrows 10000

# If the examiners provide their own files (e.g. train.csv / test.csv):
python src/run_pipeline.py --train train.csv --test test.csv --nrows 10000
```

**Data import is limited to the first 10,000 lines.** `--nrows` is passed straight to pandas, so only those rows are ever read:

```python
# src/train_ashot.py (line 82): TRAIN
pd.read_csv(path, chunksize=chunk_size, nrows=10000)
# src/predict_ashot.py (line 85): TEST
pd.read_csv(input_path, usecols=..., chunksize=chunk_size, nrows=10000)
```

This single command:

1. trains the multiview experts on the first 10,000 TRAIN rows;
2. predicts the first 10,000 TEST rows with the fresh model **and** with the archived final model;
3. writes `outputs/demo/predictions_fresh_model.csv` and `outputs/demo/predictions_final_model.csv`;
4. prints per-target statistics and the correlation between the two models.

It runs in about **15 seconds** on a laptop CPU. Example output:

```
[1/3] Training on the first 10000 TRAIN rows
Sample / fit / ref 10000 7424 2576
[2/3] Predicting the first 10000 TEST rows
[3/3] Summary
  predictions_fresh_model.csv: 10000 rows
    valence_chunks_weighted_mean: mean=0.485 sd=0.081 min=0.160 max=0.850
    arousal_chunks_weighted_mean: mean=0.518 sd=0.079 min=0.339 max=0.706
  fresh vs final model correlation, valence_chunks_weighted_mean: 0.932
  fresh vs final model correlation, arousal_chunks_weighted_mean: 0.971
```

The steps can also be run separately:

```bash
python src/train_ashot.py   --nrows 10000 --sample-n 10000   # → outputs/refit_ashot/
python src/predict_ashot.py --nrows 10000                    # → outputs/ashot_predictions_10000.csv
```

Calibration is computed on the rows that are scored, so a 10,000-row slice gives slightly different values from a full-TEST run.

---

## Reproducing the submissions

Every script prints its progress, writes only to `outputs/`, and never modifies the archived predictions.

| Goal | Command | Time | Check |
| --- | --- | --- | --- |
| Rebuild both final submissions from frozen model outputs | `python src/replay_predictions.py` | seconds | Max difference ≤ 2e-11 against the archived files |
| Full TEST prediction with the expert model (Arousal 0.69) | `python src/predict_ashot.py` | minutes | `outputs/reproduced_ashot_identity.csv` |
| Retrain the expert model (historical 60k sample) | `python src/train_ashot.py` | minutes | Asserts the historical sample sizes |
| Refit the annotated head, re-selecting blend weights | `python src/train_manual_head.py --redo-cv` | minutes | Recovers V 0.2/0.8, A 0.7/0.3 and the original Ridge alphas |
| Predict with the refitted head (Valence 0.63) | `python src/predict_manual_head.py --model-dir outputs/refit_manual_head` | minutes | Fails unless it matches the archived file to 1e-5 (observed about 1e-15) |
| Validate the whole package | `python tools/verify_package.py` | minutes | Writes `verification/package_checks.json` |

Upstream feature generation (optional):

```bash
python src/build_text_en.py                 # English text view
python src/rebuild_tfidf_svd.py outputs/text_en_all.parquet outputs/tfidf.parquet outputs/tfidf_models
python src/prepare_token_data.py            # token arrays for the token model
python src/token_model/train_tok.py --device cuda
python src/token_model/extract_tok.py --all --ckpt outputs/token_data/ckpt_base.pt
```

The original token-encoder checkpoint could not be transferred off the training machine. All 264 token features it produced are included in the feature tables, so the final head remains fully reproducible. A fresh token-model run is a retrain, not a bit-for-bit reproduction.

Every script accepts `--help`.

---

## Results

Recorded leaderboard CCC (full log: [results/leaderboard_scores.csv](results/leaderboard_scores.csv)):

| Submission | Valence | Arousal |
| --- | :---: | :---: |
| First LightGBM baseline | 0.26 | 0.09 |
| Two-feature baseline, uncalibrated | 0.43 | 0.23 |
| Two-feature baseline, calibrated | 0.54 | 0.60 |
| Representation-study ensemble | 0.61 | 0.58 |
| **Annotated Ridge/LightGBM blend** | **0.63** | 0.59 |
| **Multiview experts, identity output** | — | **0.69** |
| Multiview experts, tanh output | — | 0.66 |



---

## Task 2: AgoraMetrics web app

🌐 **Live app: <https://ashotakopov.github.io/agorametrics/>**

**AgoraMetrics: Parliamentary Discourse Observatory**, *"Understand how democracy speaks."* It's a non-partisan, open research web app for exploring parliamentary discourse across countries, policy topics and time:

- **Emotion signals:** speeches are scored on eight emotions with a political-emotion mDeBERTa model.
- **Policy domains:** each speech is assigned to one of 22 policy areas (ParlaCAP).
- **Explorers:** a country explorer (four democracies, including a France focus page), an interactive explorer comparing institutions, topics, emotions and periods, and a policy atlas.
- **Event analysis:** before/after views of discourse around major political events.
- **Open data:** CSV downloads of the aggregate data and a methodology page.

---

## Code quality

- PEP 8 throughout (79-character lines), checked with `ruff` and `pycodestyle`.
- Every module and function has a docstring, and every script has `main()` and `--help`.
- Paths are resolved from the code's own location, so scripts run from any working directory.
- Each refactored script was checked numerically against the original implementation.

```bash
pip install ruff pycodestyle
ruff check src tools
pycodestyle src tools
```

---

## License

Released under the [MIT License](LICENSE).
