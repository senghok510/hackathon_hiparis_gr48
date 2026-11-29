"""Apply fitted label-free tabular representations to new feature rows.

Input must include the dictionary's 214 supplied numeric columns and the 128
cached TF-IDF/SVD columns. --svd can add the latter from id-keyed tables.
No sentiment-labelled readout is loaded or fitted here.
"""
from pathlib import Path
import argparse
import numpy as np,pandas as pd,joblib,torch
from train_representations import AE,GroupTransformer,Predictor,family
P=Path(__file__).resolve().parent

def read(f):
    f=Path(f)
    if f.suffix=='.pkl':return pd.read_pickle(f)
    if f.suffix=='.parquet':return pd.read_parquet(f)
    return pd.read_csv(f)

def transform(frame,method):
    a=joblib.load(P/'models/scaler.joblib');cols=a['columns'];med,mu,sd=a['scaler']
    native=method in ['native_kmeans32','native_pca32','native_barlow32']
    if method=='native_raw_dae32' or native:
        cols=cols[:214];med=med[:214];mu=mu[:214];sd=sd[:214]
    missing=set(cols)-set(frame)
    if missing:raise ValueError(f'Missing {len(missing)} feature columns; add --svd inputs. Examples: {sorted(missing)[:5]}')
    raw=frame[cols].to_numpy(dtype='float32');raw=np.where(np.isfinite(raw),raw,med).astype('float32')
    x=np.clip((raw-mu)/sd,-8,8).astype('float32')
    if native:
        models=joblib.load(P.parents[2]/'work/cache/v2/native_tfidf.joblib')
        dim=models['fr'][1].n_components;z=np.zeros((len(frame),2*dim),dtype='float32')
        for j,lg in enumerate(['fr','en']):
            m=frame.source.isin(['assemblee','senat']).values
            if lg=='en':m=~m
            vec,svd,_,_=models[lg]
            if m.any():z[m,j*dim:(j+1)*dim]=svd.transform(vec.transform(frame.loc[m,'clean_text'].fillna('').values))
        fn='native_barlow_scaler' if method=='native_barlow32' else method
        a=joblib.load(P/'models'/f'{fn}.joblib');x=np.column_stack([x,z])
        x=np.clip((x-a['mean'])/a['sd'],-8,8)
        if method=='native_barlow32':
            net=AE(x.shape[1],32);net.load_state_dict(torch.load(P/'models/native_barlow32.pt',map_location='cpu',weights_only=True));net.eval()
            with torch.no_grad():return torch.cat([net.encode(b) for b in torch.tensor(x).split(2048)]).numpy()
        return a['model'].transform(x)
    if method.startswith('pca') or method=='kmeans_distance32':
        fn='kmeans32' if method=='kmeans_distance32' else method
        return joblib.load(P/'models'/f'{fn}.joblib').transform(x)
    if method in ['ae16','ae32','ae64','dae16','dae32','group_dae32','vae32','family_transformer32','native_raw_dae32','barlow32']:
        if method=='native_raw_dae32':x=x[:,:214];cols=cols[:214]
        groups=[np.flatnonzero(np.array([family(c) for c in cols])==f).tolist() for f in sorted(set(map(family,cols)))]
        z=64 if method=='ae64' else (16 if method in ['ae16','dae16'] else 32)
        net=GroupTransformer(groups,z) if method=='family_transformer32' else AE(x.shape[1],z,method=='vae32')
    elif method.endswith('_mlp_latent32'):
        base=method.removesuffix('_latent32');target='nrc' if '_nrc_' in method else ('punctuation' if '_punctuation_' in method else 'context')
        mask=np.array([family(c)=='D' or (not method.startswith('glove_') and family(c)=='E') for c in cols])
        x=x[:,mask];out=32 if target=='nrc' else (5 if target=='punctuation' else 28)
        net=Predictor(x.shape[1],out);method=base
    else:raise ValueError(f'Unsupported method {method}')
    net.load_state_dict(torch.load(P/'models'/f'{method}.pt',map_location='cpu',weights_only=True));net.eval()
    with torch.no_grad():
        if isinstance(net,Predictor):return torch.cat([net.enc(b) for b in torch.tensor(x).split(2048)]).numpy()
        return torch.cat([net.encode(b) for b in torch.tensor(x).split(2048)]).numpy()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--svd',nargs='*',default=[])
    ap.add_argument('--method',default='kmeans_distance32');ap.add_argument('--output',required=True);args=ap.parse_args()
    d=read(args.input)
    for f in args.svd:
        s=read(f);new=['id']+[c for c in s if c!='id' and c not in d]
        d=d.merge(s[new],on='id',how='left',validate='one_to_one')
    z=transform(d,args.method)
    if not np.isfinite(z).all():raise ValueError('Encoder produced nonfinite values')
    pd.DataFrame({'id':d.id.values,**{f'{args.method}_{j:02d}':z[:,j] for j in range(z.shape[1])}}).to_csv(args.output,index=False)
    print(f'{len(d)} rows, {z.shape[1]} latent coordinates -> {args.output}')

if __name__=='__main__':main()
