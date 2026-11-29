"""Assemble text_en for every train/test row: English rows keep clean_text, French rows get the opus-mt translation."""
import pandas as pd
T = '/workspace/hick/tr'
tr = pd.read_parquet(f'{T}/full_f32/translated.parquet')          # text, text_en, in fr_unique order
fr = pd.read_parquet(f'{T}/fr_map.parquet')                         # id, split, source, fr_idx
fr['text_en'] = tr.text_en.values[fr.fr_idx.values]
en = pd.read_parquet(f'{T}/en_rows.parquet').rename(columns={'clean_text': 'text_en'})
out = pd.concat([en[['id', 'split', 'source', 'text_en']], fr[['id', 'split', 'source', 'text_en']]], ignore_index=True)
out['text_en'] = out.text_en.fillna('')
out.to_parquet(f'{T}/text_en_all.parquet', compression='zstd')
print(out.shape, out.groupby(['split', 'source']).size().to_dict())
