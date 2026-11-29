# Hi!ckathon #7 — Group 48: Parliamentary Valence & Arousal Prediction

Official GitHub repository for **Group 48** in the **Hi! PARIS Hi!ckathon #7** data science competition (French and English parliamentary speech sentiment analysis).

---

## Overview & Scientific Methodology

This repository documents and reproduces two complementary approaches developed for predicting **Valence (V)** and **Arousal (A)** on French and English parliamentary excerpts (`Assemblée nationale`, `Sénat`, UK `Commons`, US `Congress`) in the absence of official training labels:

1. **Annotated 636D Ridge / LightGBM Blend (`pred_test_v3_manual_blend.csv`) — Best Leaderboard Valence (`0.63`)**
   - Combines 372 engineered lexical, semantic, rhetorical, GloVe, NRC-VAD, and translated word/character TF-IDF+SVD features (`full_base.parquet`) with 264 representations extracted from a from-scratch self-supervised token Transformer (`tokfeat_base_all_tm16.parquet`).
   - Fits median imputation, a 1,000-quantile Gaussian `QuantileTransformer`, and `StandardScaler` on **14,939 unlabeled pool feature rows only**.
   - Trains regularized `RidgeCV` and deterministic `LightGBM` regressors on **622 team-annotated rows** with 10-fold CV blend weights (**Ridge/LightGBM = 0.2/0.8 for V**, **0.7/0.3 for A**).
2. **Multiview Out-of-Family Expert Ensemble (`ashot_01_experts_identity.csv`) — Best Leaderboard Arousal (`0.69`)**
   - Constructs linguistic anchor pseudo-targets from supplied feature families without external sentiment labels.
   - Fits out-of-family `Ridge(alpha=10)` experts across rank-normalized tabular and native text TF-IDF+SVD views (`ABDEFGHI` with `midrank_normal` for V; `ADEFGHI` with `midrank_uniforme` for A) and averages standardized expert outputs under the **identity** output transform.
3. **Lin's CCC Known-Moment Calibration**
   - Both pipelines calibrate raw predictions to prescribed working moments (**V: mean `0.485`, SD `0.081`; A: mean `0.518`, SD `0.079`**) clipped to `[0, 1]` to align with Lin's Concordance Correlation Coefficient (CCC).
   - No combined hybrid submission was created from the two separate final models.

For complete scientific documentation, start with [the paper brief](docs/06_PAPER_BRIEF.md), followed by [data and features](docs/01_DATA_AND_FEATURES.md), [team methodology](docs/03_TEAM_PROGRESS.md), [multiview expert methodology](docs/04_ASHOT_PROGRESS.md), [evaluation and results](docs/05_EVALUATION_AND_RESULTS.md), and [reproduction details](docs/07_REPRODUCTION.md).

---

## Repository Structure

| Path | Role | Included in Git |
| --- | --- | --- |
| `src/` | **Production pipeline**: evaluation (`metrics.py`), frozen-component replay (`replay_predictions.py`), annotated-head training & inference (`train_manual_head.py`, `predict_manual_head.py`), multiview expert training & inference (`train_ashot.py`, `predict_ashot.py`, `research_next.py`), and upstream text/SVD/token scripts (`build_text_en.py`, `rebuild_tfidf_svd.py`, `prepare_token_data.py`, `token_model/`) | Yes |
| `configs/` | Canonical feature schemas (`manual_feature_columns.json`, `feature_families.json`), linguistic anchors (`ashot_anchors.json`), and final method summary (`final_methods.json`) | Yes |
| `docs/` | Scientific reports (`01`–`07`), bilingual feature dictionary (`Features_dictionary_EN_FR.xlsx`), original feature explainers, and bibliography (`REFERENCES.md`, `references.bib`) | Yes |
| `results/` | Recorded Hi!ckathon #7 leaderboard log (`leaderboard_scores.csv`) and harmonized local CCC metrics (`final_method_ccc.csv`) | Yes |
| `tools/` | Offline package verifier (`verify_package.py`), official NRC-VAD lexicon downloader (`fetch_nrc_resources.py`), and packaging utilities (`assemble.py`, `port_token_sources.py`, `finalize_archives.py`) | Yes |
| `verification/` | Environment snapshot (`environment.json`), package check logs/JSONs, and file manifests (smoke model binaries excluded) | Yes (lightweight) |
| `resources/` | Original NRC-VAD license/README files (lexicon data omitted per author terms) | READMEs only |
| `archive/` | Preserved historical exploration scripts, notebooks (`04`–`14`), and experiment reports (large binary/CSV dumps excluded) | Code, notebooks & reports |
| `data/`, `models/`, `predictions/`, `outputs/` | Large datasets/Parquet feature tables, serialized model binaries, full 372,812-row prediction CSVs, and generated runtime outputs | Ignored via `.gitignore` |

---

## Installation

Use **Python 3.12–3.14**. Core CPU dependencies are pinned in [requirements-core.txt](requirements-core.txt) (recorded in [verification/environment.json](verification/environment.json)); optional PyTorch/translation packages for upstream token retraining are listed in [requirements-optional.txt](requirements-optional.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-core.txt
```

> **macOS note for LightGBM:** If importing `lightgbm` raises `Library not loaded: @rpath/libomp.dylib`, install OpenMP via `brew install libomp` or point `DYLD_LIBRARY_PATH` to the `libomp.dylib` bundled inside `scikit-learn` (e.g., `site-packages/sklearn/.dylibs`).

---

## Execution

All entry points resolve paths relative to the repository root (`__file__`) and use fixed random seeds (`seed=0`, `CV_SEED=1`, `DEFAULT_SEED=42`, `SVD_RANDOM_STATE=2026`). Commands below assume local `data/`, `models/`, and `predictions/` artifacts are present.

### 1. Fast 10,000-Row Preprocessing & Inference Smoke Test (No Retraining)

```bash
python src/predict_manual_head.py \
  --model-dir models/manual_head \
  --max-rows 10000 \
  --output /tmp/manual_head_10k.csv
```

### 2. Full Verification, Replay & Metric Evaluation

```bash
# Reconstruct and numerically verify both final submissions from frozen components
python src/replay_predictions.py

# Evaluate local validation-proxy CCC (Lin's CCC)
python src/metrics.py predictions/pred_test_v3_manual_blend.csv
python src/metrics.py predictions/ashot_01_experts_identity.csv

# Run end-to-end offline verification suite (schemas, CCC, split separation, relocated replay, links)
python tools/verify_package.py
```

### 3. Full Final-Head Refit & Inference (Optional)

```bash
# Refit 636D Ridge + LightGBM head and recover 10-fold CV blend weights
python src/train_manual_head.py --redo-cv

# Run full 372,812-row inference from packaged Parquet feature tables
python src/predict_manual_head.py --model-dir outputs/refit_manual_head
```

### 4. Multiview Expert Inference & Reconstructed Training (Requires Raw CSVs in `data/raw/`)

```bash
python src/predict_ashot.py
# Standalone reconstructed refit on x_train_final.csv.gz:
python src/train_ashot.py
```

---

## Key Results

| Submission / Model | Method Summary | Local Proxy CCC (V) | Local Proxy CCC (A) | Leaderboard CCC (V) | Leaderboard CCC (A) |
| --- | --- | ---: | ---: | ---: | ---: |
| `pred_test_v3_manual_blend.csv` | 636D Annotated Ridge + LightGBM blend (`0.2/0.8` V, `0.7/0.3` A) | **0.7374** | **0.8561** | **0.63** | 0.59 |
| `ashot_01_experts_identity.csv` | Multiview out-of-family Ridge experts (identity output) | 0.5345 | 0.7730 | — | **0.69** |
| `ashot_02_experts_tanh_A.csv` | Multiview out-of-family Ridge experts (`tanh` arousal shaping) | 0.5345 | 0.7991 | — | 0.66 |
| `pred_test_v3_candidate.csv` | Earlier unblended candidate | 0.6270 | 0.7672 | — | 0.41 |

*Local proxy CCC uses the 3,728-row rescaled validation-proxy set (`mock_moment_matched` in [results/final_method_ccc.csv](results/final_method_ccc.csv)). Dashes denote submissions not evaluated on that axis on the competition leaderboard. Notably, `tanh` shaping improved local proxy Arousal CCC (`+0.0261`) while decreasing leaderboard Arousal CCC (`0.69 -> 0.66`), illustrating proxy/hidden-scorer divergence.*

---

## Limitations & Reproducibility Boundaries

- **GitHub Artifact Scope:** Large raw datasets, Parquet feature tables (`full_base.parquet` 432 MB, `tokfeat_base_all_tm16.parquet` 183 MB), model binaries (`models_08.joblib` 124 MB, `models/`), and full 372,812-row CSVs (`predictions/`, `outputs/`) exceed GitHub size limits and are excluded via [.gitignore](.gitignore). Running inference or replay locally requires placing those artifacts in their respective directories.
- **Missing Upstream Token Checkpoint:** The original GPU base token-encoder checkpoint (`.pt`) timed out during remote transfer and is not included. All 264 frozen token features for full TEST, the 622 annotations, and the 14,939-row preprocessing pool are packaged locally, preserving full downstream reproducibility; scratch retraining code (`src/token_model/`) and frozen vocabulary/GloVe-NRC lookup are provided for upstream rebuilding, though stochastic scratch retraining does not reproduce the missing checkpoint bit-for-bit.
- **Raw CSV Dependency for Native Expert Inference:** `src/predict_ashot.py`, `src/train_ashot.py`, and `src/build_text_en.py` require `data/raw/x_train_final.csv.gz` and `data/raw/x_test_final.csv.gz`, which are not stored in Git.
- **Validation & Label Caveats:** The 622-row manual annotation head used row-level 10-fold CV (which does not group exact duplicate texts), and local proxy CCC scores do not directly predict hidden leaderboard ranking.
- **External Lexicon Licensing:** Standalone NRC-VAD lexicon files are not redistributed; use [tools/fetch_nrc_resources.py](tools/fetch_nrc_resources.py) to fetch them directly from the author under their research terms.

---

## Attribution

Developed by **Group 48** for **Hi!ckathon #7**, organized by **Hi! PARIS** (Interdisciplinary Center on Data Analytics and Artificial Intelligence, Institut Polytechnique de Paris & HEC Paris). Released under the [MIT License](LICENSE).
