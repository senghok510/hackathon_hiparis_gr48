"""Build per-token frozen 50D GloVe inputs from the supplied English text view."""
import json,re,hashlib,os
from pathlib import Path
import numpy as np
import pandas as pd
from common import P
asset=P/'assets'/'glove.6B.50d.txt'
if (P/'assets'/'glove50.npy').exists() and (P/'assets'/'glove_vocab.json').exists():
    emb=np.load(P/'assets'/'glove50.npy');vocab=json.loads((P/'assets'/'glove_vocab.json').read_text())
else:
    vectors=[np.zeros(50,np.float32)];vocab={}
    with asset.open() as f:
        for line in f:
            w,*nums=line.rstrip().split(' ')
            if len(nums)==50:vocab[w]=len(vectors);vectors.append(np.array(nums,dtype=np.float32))
    emb=np.stack(vectors);np.save(P/'assets'/'glove50.npy',emb)
    (P/'assets'/'glove_vocab.json').write_text(json.dumps(vocab))
DATA=Path(os.environ.get('DEMOCRACY_DATA_ROOT',P.parent.parent))
meta=pd.read_parquet(P/'meta.parquet')
if (DATA/'x_train_final.csv').exists():
    texts=pd.concat([pd.read_csv(DATA/f'x_{s}_final.csv',usecols=['id','clean_text','source']) for s in ['train','test']]).set_index('id').reindex(meta.id)
    fr=pd.read_parquet(DATA/'translation'/'text_en_french_rows.parquet').set_index('id')
    texts['text_en']=texts.clean_text;need_fr=texts.source.isin(['assemblee','senat'])
    assert set(texts.index[need_fr])<=set(fr.index)
    texts.loc[need_fr,'text_en']=fr.text_en.reindex(texts.index[need_fr])
else:
    texts=pd.read_parquet('/workspace/hick/tr/text_en_all.parquet').set_index('id').reindex(meta.id)
    fr=pd.read_parquet('/workspace/hick/tr/text_en_french_rows.parquet').set_index('id')
assert not texts.text_en.isna().any()
# Verify that the cached translation view equals the supplied French-row map.
assert texts.loc[fr.index,'text_en'].equals(fr.text_en)
pat=re.compile(r'[^\W\d_]+');out=np.zeros((len(meta),64),dtype=np.int32);coverage=[]
for i,text in enumerate(texts.text_en):
    tokens=pat.findall(str(text).lower());ids=[vocab[t] for t in tokens if t in vocab]
    if len(ids)>64:ids=np.array(ids)[np.linspace(0,len(ids)-1,64).round().astype(int)]
    out[i,:len(ids)]=ids
    if i%100000==0:print('tokenized',i,flush=True)
np.save(P/'token_ids64.npy',out)
# Direct pooled controls. A nonlinear encoder must improve over these to add value.
mom=np.zeros((len(out),200),dtype=np.float32)
for start in range(0,len(out),4096):
    ids=out[start:start+4096];v=emb[ids];mask=ids!=0;n=np.maximum(mask.sum(1),1)[:,None]
    mean=v.sum(1)/n;sd=np.sqrt(np.maximum((v*v).sum(1)/n-mean*mean,0))
    mx=np.where(mask[:,:,None],v,-1e9).max(1);mn=np.where(mask[:,:,None],v,1e9).min(1)
    mx[~mask.any(1)]=0;mn[~mask.any(1)]=0
    mom[start:start+len(ids)]=np.concatenate([mean,sd,mx,mn],axis=1)
np.save(P/'token_moments.npy',mom)
embedding_hash=hashlib.sha256(asset.read_bytes()).hexdigest() if asset.exists() else json.loads((P/'token_provenance.json').read_text())['sha256']
(P/'token_provenance.json').write_text(json.dumps(dict(embedding='GloVe 6B 50d',url='https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip',sha256=embedding_hash,tokenization='Unicode letters; lowercase; omit OOV',max_tokens=64,long_text='64 equally spaced known tokens across entire excerpt',parameters='Frozen lookup; all encoder weights initialized from scratch'),indent=2))
print('TOKEN PREPARATION COMPLETE',out.shape,flush=True)
