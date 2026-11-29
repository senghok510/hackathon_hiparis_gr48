#!/bin/bash
# re-score every earlier experiment under the known-moment protocol (evalkit.py)
cd /home/nucrow/W/HiParis/Hickathon/work/ssl
PY=/tmp/claude-1000/-home-nucrow-W-HiParis-Hickathon/dc981f08-f7e4-485c-81d3-5434abaf0b48/scratchpad/venv/bin/python
set -x
$PY baselines.py
$PY pretext_eval.py
$PY latent_eval.py data/tab_latents.parquet tab pca16_ pca32_ pca64_ ae16_ ae32_ ae64_ dae64_ scarf64_ fmae16_ fmae32_ fmae64_
$PY latent_eval.py data/tokfeat_base.parquet tok_base tm_ tc_ tok_
$PY latent_eval.py data/tokfeat_native.parquet tok_native tm_
$PY latent_eval.py data/tokfeat_dann.parquet tok_dann tm_
$PY latent_eval.py data/tok/tokfeat_cpu_small.parquet tok_cpu_small tm_
$PY latent_eval.py data/tok_native/tokfeat_native_cpu.parquet tok_native_cpu tm_
$PY combo_eval.py
echo ALLDONE
