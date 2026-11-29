"""Build bounded-memory, sentiment-label-isolated inputs for the SSL study."""
from pathlib import Path
import hashlib, json, re, pickle, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 20261128

def key(t):
    # Word-only grouping also keeps punctuation variants together.
    s = ' '.join(re.findall(r"\w+", str(t).casefold()))
    return hashlib.blake2b(s.encode(), digest_size=12).hexdigest()

def main():
    t0 = time.time()
    va = ROOT / 'work/validation'
    d = pd.concat([pd.read_parquet(va/'val10k_feats.parquet').assign(part='pool10k'),
                   pd.read_parquet(va/'val5k_feats.parquet').assign(part='holdout5k')])
    d = d.drop_duplicates('id').dropna(subset=['V_proxy','A_proxy']).reset_index(drop=True)
    # Never draw small-label training examples from holdout5k or the actual mock test.
    mock = pd.read_csv(va/'y_test_1pct_mock.csv')
    mids = set(mock.id)
    mp=[]
    for c in pd.read_csv(ROOT/'Hi!ckathon-Challenge/x_test_final.csv',chunksize=40000):
        mp.append(c[c.id.isin(mids)])
    m = pd.concat(mp,ignore_index=True).merge(mock,on='id',validate='one_to_one')
    m = m.rename(columns={'valence_chunks_weighted_mean':'V_proxy',
                          'arousal_chunks_weighted_mean':'A_proxy'}).assign(part='mock_test')
    header = pd.read_csv(ROOT/'Hi!ckathon-Challenge/x_train_final.csv',nrows=0).columns
    cols = [c for c in header if c not in ['id','source','date','clean_text']]
    e = pd.concat([d,m],ignore_index=True)
    e['clean_text']=e.clean_text.fillna('')
    e['group']=e.clean_text.map(key)
    blocked=set(e.group)
    # A group represented in the pool and another partition belongs only to the pool.
    poolkeys=set(e.loc[e.part=='pool10k','group'])
    collisions=e.part.ne('pool10k') & e.group.isin(poolkeys)
    e=e.loc[~collisions].reset_index(drop=True)
    e[['id','source','part','group','V_proxy','A_proxy']].to_parquet(OUT/'labels.parquet',index=False)
    e[['id','source','part','group','clean_text']+cols].to_parquet(OUT/'eval_features.parquet',index=False)
    print('eval',e.groupby('part').size().to_dict(),'excluded pool overlaps',int(collisions.sum()),flush=True)
    # Sample the whole original train evenly by row, then deduplicate before fitting.
    selected=[]
    for i,c in enumerate(pd.read_csv(ROOT/'Hi!ckathon-Challenge/x_train_final.csv',chunksize=40000)):
        c=c.sample(frac=.25,random_state=SEED+i)
        c['clean_text']=c.clean_text.fillna('')
        c['group']=c.clean_text.map(key)
        c=c.loc[~c.group.isin(blocked)]
        selected.append(c[['id','source','group','clean_text']+cols])
    u=pd.concat(selected,ignore_index=True).drop_duplicates('group').reset_index(drop=True)
    assert not set(u.group)&blocked
    u.to_parquet(OUT/'unlabeled.parquet',index=False)
    print('unlabeled',u.shape,'read seconds',round(time.time()-t0),flush=True)
    # Align both precomputed SVD families by id, asserting complete lookup coverage.
    wanted=set(u.id)|set(e.id)
    sv=[]
    for f in ['svd_word.parquet','svd_char.parquet']:
        parts=[]
        for b in pq.ParquetFile(ROOT/'work/cache/tfidf_svd'/f).iter_batches(batch_size=50000):
            b=b.to_pandas(); parts.append(b.loc[b.id.isin(wanted)])
        b=pd.concat(parts,ignore_index=True).set_index('id')
        assert b.index.is_unique
        sv.append(b)
    s=pd.concat(sv,axis=1)
    assert not s.reindex(list(wanted)).isna().any().any()
    s.reindex(u.id).reset_index().to_parquet(OUT/'unlabeled_svd.parquet',index=False)
    s.reindex(e.id).reset_index().to_parquet(OUT/'eval_svd.parquet',index=False)
    # Frozen GloVe is the only externally pretrained embedding used in this study.
    import shutil
    for fn in ['glove50.npy','glove_vocab.pkl']:
        shutil.copyfile(ROOT/'work/cache'/fn,OUT/fn)
    # Plain-object pickles also work in a torch environment without pyarrow.
    for fn in ['labels','eval_features','unlabeled','unlabeled_svd','eval_svd']:
        frame=pd.read_parquet(OUT/f'{fn}.parquet')
        for c in frame:
            if pd.api.types.is_string_dtype(frame[c].dtype): frame[c]=frame[c].astype(object)
        frame.columns=pd.Index(list(frame.columns),dtype=object)
        frame.index=pd.RangeIndex(len(frame))
        frame.to_pickle(OUT/f'{fn}.pkl')
    meta={'seed':SEED,'unlabeled_n':len(u),'unlabeled_sources':u.source.value_counts().to_dict(),
          'eval_parts':e.groupby('part').size().to_dict(),'numeric_columns':cols,
          'grouping':'lowercase Unicode word tokens; punctuation removed',
          'excluded_pool_overlap_rows':int(collisions.sum()),'seconds':time.time()-t0}
    (OUT/'data_manifest.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=='__main__': main()
