#!/bin/bash
# Waits for the translation, assembles text_en, fits word and char TF-IDF+SVD in parallel, merges.
cd /workspace/hick/tr
while [ ! -f full_f32/translated.parquet ]; do sleep 20; done
sleep 5
/venv/main/bin/python build_text_en.py
/venv/main/bin/python tfidf_svd.py text_en_all.parquet svd_word.parquet models --only tfidf_svd --jobs 24 > tfidf_word.log 2>&1 &
/venv/main/bin/python tfidf_svd.py text_en_all.parquet svd_char.parquet models --only char_tfidf_svd --jobs 24 > tfidf_char.log 2>&1 &
wait
/venv/main/bin/python -c "
import pandas as pd
a=pd.read_parquet('svd_word.parquet'); b=pd.read_parquet('svd_char.parquet')
m=a.merge(b,on='id'); m.to_parquet('tfidf_svd_all.parquet',compression='zstd'); print('merged',m.shape)"
echo PIPELINE_DONE
