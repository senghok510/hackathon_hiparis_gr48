"""Step 0 (laptop): build the small upload files for the GPU box from the challenge CSVs.

Writes to <out_dir>:
  fr_unique.parquet   column `text`: unique French clean_text values (assemblee + senat, train + test)
  fr_map.parquet      id, split, source, fr_idx  (row -> index into fr_unique)
  en_rows.parquet     id, split, source, clean_text for UK/US rows (text_en = clean_text for these)
  probe_rows.parquet  600 French rows of sample_x_test.csv with >= 8 words (all columns, for scoring probes)
  probe_in.parquet    id, clean_text of those rows (input to probes/tr_probe.py)
  probe2_in.parquet   the subset with > 100 words (input to probes/tr_probe2.py)
  probe3_in.parquet   probe rows as column `text` (input to tr_full_ct2.py for the precision test)
Usage: python prepare_inputs.py <challenge_dir> <out_dir>
"""
import os, sys
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
FR = {'assemblee', 'senat'}
parts = []
for name in ('x_train_final', 'x_test_final'):
    d = pd.read_csv(f'{src}/{name}.csv', usecols=['id', 'source', 'clean_text'])
    d['split'] = name.split('_')[1]
    parts.append(d)
a = pd.concat(parts, ignore_index=True)
a['clean_text'] = a.clean_text.fillna('')
fr = a.source.isin(FR)

u = a.clean_text[fr].drop_duplicates().reset_index(drop=True)
pd.DataFrame({'text': u.values}).to_parquet(f'{out}/fr_unique.parquet')
idx = pd.Series(range(len(u)), index=u.values)
m = a[fr][['id', 'split', 'source']].copy()
m['fr_idx'] = idx.loc[a.clean_text[fr].values].values
m.to_parquet(f'{out}/fr_map.parquet', compression='zstd')
a[~fr][['id', 'split', 'source', 'clean_text']].to_parquet(f'{out}/en_rows.parquet', compression='zstd', compression_level=19)
print('french rows', fr.sum(), 'unique', len(u), '| english rows', (~fr).sum())

s = pd.read_csv(f'{src}/sample_x_test.csv')
s = s[s.source.isin(FR)]
s = s[s.clean_text.fillna('').str.split().str.len() >= 8].sample(600, random_state=0)
s.to_parquet(f'{out}/probe_rows.parquet')
s[['id', 'clean_text']].to_parquet(f'{out}/probe_in.parquet')
s[s.clean_text.str.split().str.len() > 100][['id', 'clean_text']].to_parquet(f'{out}/probe2_in.parquet')
s[['id', 'clean_text']].rename(columns={'clean_text': 'text'}).to_parquet(f'{out}/probe3_in.parquet')
print('probe rows', len(s))
