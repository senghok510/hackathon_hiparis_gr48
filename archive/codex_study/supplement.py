"""Fixed-alpha learning-curve completion and feature-family ablations."""
import json
import numpy as np
from common import *
x,cols,meta,ix,y,folds=load();families=json.loads((P/'families.json').read_text())
def idx(f):return [i for i,c in enumerate(cols) if f(c)]
direct={
 'direct_all':list(range(len(cols))),
 'direct_glove':idx(lambda c:c.startswith('glove_')),
 'direct_tfidf':idx(lambda c:'tfidf_svd' in c),
 'direct_lexical_context':idx(lambda c:c.startswith(('nrc_','ctx_'))),
}
lc=[json.loads(s) for s in (P/'learning_curves.jsonl').read_text().splitlines()]
for name in sorted(set(r['base'] for r in lc)):
    target=PRED/f'{name}_n622_s2026.npy'
    if target.exists():continue
    if name in direct:z=x[:,direct[name]]
    elif name=='token_moments200':z=np.load(P/'token_moments.npy',mmap_mode='r')
    else:
        repname=name.removeprefix('ssl_') if name.startswith('ssl_linear_') else name
        if (REP/f'{repname}.npy').exists():z=np.load(REP/f'{repname}.npy',mmap_mode='r')
        else:
            import torch
            from torch import nn
            torch.set_num_threads(4)
            ckpt=torch.load(OUT/f'{repname}.pt',map_location='cpu',weights_only=False)
            ii=ckpt['input_indices'];k=ckpt['latent'];is_vae=ckpt['vae']
            enc=nn.Sequential(nn.Linear(len(ii) if ii is not None else x.shape[1],256),nn.GELU(),nn.Linear(256,k*(2 if is_vae else 1)))
            enc.load_state_dict({key.removeprefix('encoder.'):value for key,value in ckpt['state'].items() if key.startswith('encoder.')});enc.eval()
            zz=[]
            with torch.no_grad():
                for start in range(0,len(x),16384):
                    a=np.array(x[start:start+16384]);a=a[:,ii] if ii is not None else a
                    h=enc(torch.tensor(a));zz.append((h.chunk(2,-1)[0] if is_vae else h).numpy())
            z=np.concatenate(zz)
    saved=joblib.load(OUT/f'{name}_probe.joblib');sc=saved['scaler']
    a=np.clip(sc.transform(z[ix['manual']]),-10,10);m=Ridge(alpha=100).fit(a,y)
    pred=np.concatenate([m.predict(np.clip(sc.transform(z[ii]),-10,10)) for ii in np.array_split(ix['test'],20)])
    np.save(target,pred.astype(np.float32))
    with (P/'learning_curves.jsonl').open('a') as f:f.write(json.dumps(dict(name=target.stem,base=name,n=622,seed=2026,alpha=100))+'\n')
    print('backfilled',name,flush=True)
for name,allowed in [
 ('length_punctuation_only',{'A'}),
 ('style_length_only',{'A','F','G'}),
 ('all_without_tfidf',{'A','B','D','F','G','H'}),
 ('all_without_style',{'A','B','D','E','H','I'}),
 ('all_without_length_punctuation',{'B','D','E','F','G','H','I'}),
 ('all_without_glove',{'A','B','E','F','G','H','I'})]:
    ii=idx(lambda c:families[c] in allowed);probe('ablation_'+name,x[:,ii],ix,y,folds)
print('SUPPLEMENT COMPLETE',flush=True)
