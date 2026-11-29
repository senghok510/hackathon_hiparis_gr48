"""Convert raw CSVs to parquet: feats.parquet (numeric float32 + tfidf svd), text.parquet."""
import pandas as pd, numpy as np, time
D = '/workspace/va/data'; O = '/workspace/va/feat'
import os; os.makedirs(O, exist_ok=True)
t0 = time.time()
parts = []
for split in ['train', 'test']:
    df = pd.read_csv(f'{D}/x_{split}_final.csv', engine='pyarrow')
    df['split'] = split
    parts.append(df); print(split, df.shape, time.time() - t0, flush=True)
df = pd.concat(parts, ignore_index=True); del parts
tr = pd.read_parquet(f'{D}/translation/text_en_french_rows.parquet')
print('translation', tr.shape, tr.columns.tolist())
txtcol = [c for c in tr.columns if c != 'id'][0] if 'text_en' not in tr.columns else 'text_en'
df = df.merge(tr[['id', txtcol]].rename(columns={txtcol: 'text_en'}), on='id', how='left')
fr = df.source.isin(['assemblee', 'senat'])
print('fr rows', fr.sum(), 'missing translation', df.loc[fr, 'text_en'].isna().sum())
df.loc[~fr, 'text_en'] = df.loc[~fr, 'clean_text']
textcols = ['id', 'split', 'source', 'date', 'clean_text', 'text_en']
df[textcols].to_parquet(f'{O}/text.parquet'); print('text saved', time.time() - t0, flush=True)
num = df.drop(columns=['clean_text', 'text_en', 'date', 'source', 'split'])
nonnum = [c for c in num.columns if not np.issubdtype(num[c].dtype, np.number)]
print('non numeric', nonnum)
num = num.drop(columns=nonnum)
for f in ['svd_word', 'svd_char']:
    s = pd.read_parquet(f'{D}/tfidf_svd/{f}.parquet'); print(f, s.shape)
    num = num.merge(s, on='id', how='left')
ids = num.id.values
num = num.drop(columns=['id']).astype(np.float32); num.insert(0, 'id', ids)
num.to_parquet(f'{O}/feats.parquet')
df[['id', 'split', 'source']].to_parquet(f'{O}/meta.parquet')
print('done', num.shape, 'nan', int(num.isna().sum().sum()), time.time() - t0)
