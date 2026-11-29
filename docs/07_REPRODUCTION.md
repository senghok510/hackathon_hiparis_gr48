# Reproduction and artifact scope

## Levels of reproduction

| Task | Included inputs and entry point | Verification status |
| --- | --- | --- |
| Recreate the two final output vectors from frozen components | `src/replay_predictions.py`; manual components, Ashot raw expert scores, template | All 372,812 rows checked against archived outputs |
| Refit the final annotated head and its 10-fold blend choice | `src/train_manual_head.py --redo-cv`; 636D annotation/pool matrices | Recovered original weights and Ridge alphas |
| Predict the annotated model from full feature tables | `src/predict_manual_head.py`; saved refit heads and full 372+264 feature tables | All rows match historical predictions to about 1e-15 |
| Run Ashot's historical model from raw TEST text/features | `src/predict_ashot.py`; raw gzip and saved 08 bundle | Full inference executed and compared |
| Refit Ashot's final architecture | `src/train_ashot.py`; raw TRAIN gzip and anchor/family configs | Small-sample training smoke test passed; full historical refit not claimed |
| Reassemble the English text view | `src/build_text_en.py`; raw inputs and saved translation map | Original mapping included; no MT model invocation required |
| Refit team E/I coordinates | `src/rebuild_tfidf_svd.py`; English text view | Original code and fitted artifacts included; full SVD refit not rerun for packaging |
| Regenerate upstream token features | `src/prepare_token_data.py`, `src/token_model/` | Code, vocabulary and frozen lookup included; original base checkpoint unavailable for transfer |
| Rerun every historical experiment | `archive/` | Some original Ashot modules/cache are absent; this is not claimed |

The package is self-contained for the final numerical outputs, evaluation, annotated-head refitting/inference and Ashot's final architecture. It deliberately distinguishes those tasks from regenerating every exploratory representation or every missing historical notebook implementation.

## Runtime and core commands

`requirements-core.txt` pins the tested CPU libraries. `verification/environment.json` records actual versions. The reproduction environment used Python 3.14, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, sklearn 1.9.1, LightGBM 4.7.0 and PyArrow 26.0.1. Ashot's original archived configuration reports sklearn 1.8.0. The persisted rank-map transform is restored by the narrow compatibility class in `src/research_next.py` and was checked numerically; the original missing module has not been fabricated.

The tested scripts resolve the package root through `__file__`. They do not assume `/home/nucrow`, `/workspace/hick`, an SSH connection, or the working directory used to launch Python. Artifact filenames and feature ordering are validated. A few GB of RAM are useful for raw SVD inference; exact replay is substantially lighter. Optional upstream token training needs PyTorch and can use CUDA, but final-head reproduction needs no GPU.

```bash
python src/replay_predictions.py
python src/train_manual_head.py --redo-cv
python src/predict_manual_head.py --model-dir outputs/refit_manual_head
python src/predict_ashot.py
python src/metrics.py predictions/pred_test_v3_manual_blend.csv
python src/metrics.py predictions/ashot_01_experts_identity.csv
python tools/verify_package.py
```

Refitting writes only `outputs/` by default. It does not change the archived predictions, original datasets, or leaderboard log. No script submits to the competition or sends messages.

## Training input details

`data/training/manual_head_inputs.npz` contains pool IDs/features and annotation IDs/features/labels. It **does not contain the pool proxy labels**. The preprocessing pool has 14,939 rows; the supervised target matrix is exactly 622×2. The historical token precision is preserved: mean-state features were rounded to float16 before the training/pool matrix was assembled. Full-test features use the same rounding.

The raw annotation CSV and annotation text/source metadata are included. Normalized manual texts and mock texts have zero exact overlap, and IDs are disjoint. This is a split audit, not proof of label provenance or near-duplicate independence.

Two sizeable full-test Parquet tables are needed by `predict_manual_head.py`: `full_base.parquet` and `tokfeat_base_all_tm16.parquet`. Their row orders differ, so inference **joins token features by ID**, following the historical predictor. Assuming matching row order would be a real reproduction error. The two component predictions are standardized over full TEST before blending.

The human-annotation clarification and two latest A leaderboard scores are captured in `verification/user_clarifications.json`. The older report's proxy-origin assertion is explicitly unverified. The archived source is preserved so colleagues can distinguish historical statements from the current account.

## Raw inputs and external resources

`data/raw/x_train_final.csv.gz` and `x_test_final.csv.gz` contain the original supplied CSV bytes compressed with gzip. The source-copy manifest records both the original uncompressed SHA-256 and the gzip SHA-256. Pandas reads gzip transparently. The Italy corpus, redundant copies, original giant word2vec corpora and multi-GB exploratory latent matrices are omitted because the final reproduced methods do not require them.

Standalone NRC source lexicon files are not redistributed in this handover. Their original readmes and official download links are provided, respecting the resource author's stated no-redistribution term. `tools/fetch_nrc_resources.py` downloads them directly for colleagues who need to rebuild the older native lexical features. This download is not required by numerical replay, final annotated-head refitting or Ashot training/inference, which use the included features and final-method artifacts. Research-derived feature tables, model states and token lookup artifacts are retained as project artifacts.

The original token model uses frozen GloVe-300 lookup values; the lookup/vocabulary artifacts are included. The supplied 50D feature-reconstruction scripts reference GloVe 6B. A fresh MT run additionally requires the original Marian model and its converted CTranslate2 directory. The saved translation map makes that unnecessary for the final-method package.

## Upstream token scripts

The portable token files are generated from the archived originals by `tools/port_token_sources.py`. The changes resolve paths through the package, expose the token-data directory at extraction, and explicitly load the trusted historical checkpoint format. The model/loss mathematics are unchanged. The original files remain separately archived for comparison.

```bash
python src/build_text_en.py
python src/prepare_token_data.py
# Only after a checkpoint is restored or a new scratch training run is desired:
python src/token_model/train_tok.py --dir outputs/token_data --device cuda --tag base
python src/token_model/extract_tok.py --ckpt outputs/token_data/ckpt_base.pt --data-dir outputs/token_data --all --device cuda
```

The 16k-step/time-budget scratch training is stochastic and time-limited. A new encoder does not reconstruct the absent original checkpoint exactly. The saved full-test/annotation/pool features are the exact reference used for final-head reproducibility. Do not relabel a new encoder's scores as the old submission without a separate numerical check.

## Historical source status

Original sources in `archive/` retain their original paths, comments and result snapshots. Some old evaluation helpers train proxy probes or use label-derived scales; they are evidence of research history and do not implement the current evaluation contract. The portable `src/metrics.py` is the current comparison entry point. All paper claims should follow the method-specific account in `docs/`, not an old report's “nothing submitted” sentence.

The builder `tools/assemble.py` knows the original workspace layout and exists to record how the package was assembled. Colleagues do not run it to use the package. All core inference/training entry points operate solely on packaged artifacts.

## Checks and archives

The package verifier checks final schemas, 372,812 unique template IDs, finite bounded values, current result tables, exact-text split separation, recovered model weights, and numerical reproduction. It also runs replay from a relocated fixture outside the original project path. Full artifact fingerprints are generated separately in `verification/file_manifest.json` and `SHA256SUMS`.

The full ZIP contains the reproducible package including raw gzip and full feature tables. A smaller code-and-paper ZIP contains prose, code, configurations and compact result evidence; its `THIS_ARCHIVE.txt` explicitly identifies the omitted large artifacts. The new folder remains the full handover. Neither ZIP has been uploaded or sent automatically.
