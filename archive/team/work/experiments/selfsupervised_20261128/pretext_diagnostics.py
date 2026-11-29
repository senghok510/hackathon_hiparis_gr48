"""Check whether success on feature targets transfers to sentiment prediction."""
from pathlib import Path
import json,re,pickle
import numpy as np,pandas as pd,joblib
from sklearn.metrics import roc_auc_score,average_precision_score,r2_score
P=Path(__file__).resolve().parent

def main():
    e=pd.read_pickle(P/'eval_features.pkl');l=pd.read_pickle(P/'labels.pkl')
    a=joblib.load(P/'models/scaler.joblib');cols=a['columns'];_,mu,sd=a['scaler']
    bcols=[c for c in cols if c.startswith('nrc_')];pcols=['exclamation_present','question_present','native_applause_cue','native_laughter_cue','interruption_cue_present']
    rows=[]
    for f in sorted((P/'representations').glob('*_targets.npz')):
        name=f.stem
        if '_nrc_' in name:targets=bcols
        elif '_punctuation_' in name:targets=pcols
        elif name.startswith('native_token_'):targets=bcols+pcols
        else:continue
        pred=np.load(f)['e']
        if name.startswith('native_token_'):
            tc=joblib.load(P/'models/native_token_vocab.joblib');_,tm,ts=tc['scaler']
            pred=pred*ts+tm
        else:
            ix=[cols.index(c) for c in targets];pred=pred*sd[ix]+mu[ix]
        for part in ['holdout5k','mock_test']:
            m=l.part.eq(part).values
            for c in ['nrc_V_mean','nrc_A_mean','exclamation_present','question_present']:
                if c not in targets:continue
                z=pred[m,targets.index(c)];truth=e.loc[m,c].values
                row=dict(method=name,part=part,target=c,pearson=float(np.corrcoef(z,truth)[0,1]),r2=float(r2_score(truth,z)))
                if c.endswith('_present'):
                    row.update(auc=float(roc_auc_score(truth,z)),average_precision=float(average_precision_score(truth,z)),prevalence=float(truth.mean()))
                rows.append(row)
    pd.DataFrame(rows).to_csv(P/'pretext_results.csv',index=False)
    gv=pickle.load(open(P/'glove_vocab.pkl','rb'))
    pat=re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b",re.UNICODE)
    cov={}
    lengths=e.clean_text.map(lambda s:len(pat.findall(str(s).casefold())))
    leng=e[['source']].copy();leng['tokens']=lengths
    leng['truncated_128']=lengths>128;leng['truncated_64']=lengths>64
    leng.groupby('source').agg(mean_tokens=('tokens','mean'),fraction_truncated_128=('truncated_128','mean'),fraction_truncated_64=('truncated_64','mean')).to_csv(P/'sequence_lengths.csv')
    for lg,mask in [('fr',e.source.isin(['assemblee','senat'])),('en',e.source.isin(['uk_commons','us_congress']))]:
        n=0;h=0
        for s in e.loc[mask,'clean_text']:
            w=pat.findall(str(s).casefold());n+=len(w);h+=sum(t in gv for t in w)
        cov[lg]=dict(tokens=n,glove_hits=h,coverage=h/n)
    (P/'token_coverage.json').write_text(json.dumps(cov,indent=2))
    print(json.dumps(cov,indent=2))

if __name__=='__main__':main()
