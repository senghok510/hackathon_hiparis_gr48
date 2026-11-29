# Hi!ckathon #7 — Group 48: Parliamentary Sentiment Prediction

Official repository for **Group 48** in **Hi!ckathon #7**, organized by **Hi! PARIS**.

## Overview

This project predicts **Valence** (emotional positivity) and **Arousal** (emotional intensity) from French and English parliamentary speeches (`Assemblée nationale`, `Sénat`, UK `Commons`, and US `Congress`) without official training labels.

We developed two complementary approaches, both calibrated to target moments for **Lin's Concordance Correlation Coefficient (CCC)**:

1. **Annotated Ridge + LightGBM Blend**
   Combines engineered linguistic/semantic features and self-supervised token representations (636 features total), standardized via quantile normalization and trained on 622 team-annotated excerpts with a Ridge and LightGBM ensemble.
2. **Multiview Out-of-Family Expert Ensemble**
   Uses linguistic anchor signals across multiple tabular and text (TF-IDF + SVD) views to train out-of-family Ridge experts without external sentiment labels, aggregated with an identity output mapping.

---

## Project Structure

- `src/` — Core pipeline scripts for preprocessing, training, inference, and CCC evaluation
- `configs/` — Feature definitions, anchors, and final model configurations
- `docs/` — Detailed methodology notes, feature dictionary, and paper brief
- `results/` — Summary tables of leaderboard and local validation scores
- `tools/` — Verification and helper utilities


---

## Installation

Requires **Python 3.12–3.14**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-core.txt
```

*(On macOS, install OpenMP with `brew install libomp` if LightGBM cannot find `libomp.dylib`.)*

---

## Quick Start

Run preprocessing and inference on a 10,000-row sample:

```bash
python src/predict_manual_head.py \
  --model-dir models/manual_head \
  --max-rows 10000 \
  --output /tmp/predictions_10k.csv
```

Run the full verification suite:

```bash
python tools/verify_package.py
```



---

## Key Results

Our two approaches complement each other across the two target axes on the Hi!ckathon #7 leaderboard:

- **Best Valence (`0.63` CCC):** Achieved by the **Annotated Ridge + LightGBM Blend**, combining broad engineered features with self-supervised token representations.
- **Best Arousal (`0.69` CCC):** Achieved by the **Multiview Expert Ensemble** using the identity output transform (outperforming the nonlinear `tanh` variant at `0.66` CCC).

| Approach | Local Validation CCC (Valence) | Local Validation CCC (Arousal) | Leaderboard CCC (Valence) | Leaderboard CCC (Arousal) |
| --- | ---: | ---: | ---: | ---: |
| Annotated Ridge + LightGBM Blend | **0.74** | **0.86** | **0.63** | 0.59 |
| Multiview Expert Ensemble (Identity) | 0.53 | 0.77 | — | **0.69** |
| Multiview Expert Ensemble (Tanh) | 0.53 | 0.80 | — | 0.66 |

---

## Attribution

Developed by **Group 48** for **Hi!ckathon #7** (**Hi! PARIS** — Institut Polytechnique de Paris & HEC Paris). Licensed under the [MIT License](LICENSE).
