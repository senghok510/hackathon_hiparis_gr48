"""Verify row alignment, leakage controls, finite latents, and exported encoders."""
from pathlib import Path
import json,sys,platform,hashlib,importlib.metadata
import numpy as np,pandas as pd
from evaluate import ccc,select_labels,SEED
P=Path(__file__).resolve().parent

def main():
    u=pd.read_pickle(P/'unlabeled.pkl');e=pd.read_pickle(P/'eval_features.pkl');l=pd.read_pickle(P/'labels.pkl')
    assert np.array_equal(l.id,e.id)
    assert not set(u.group)&set(l.group)
    assert not set(l.loc[l.part=='pool10k','group'])&set(l.loc[l.part!='pool10k','group'])
    assert not {'V_proxy','A_proxy','proxy_valence','proxy_arousal'}&set(u)
    assert not {'V_proxy','A_proxy','proxy_valence','proxy_arousal'}&set(e)
    assert u.group.is_unique and u.id.is_unique
    for n in [200,400]:
        for i in range(5):
            ids=select_labels(l,n,SEED+i);assert len(ids)==n and l.loc[ids,'group'].is_unique
    assert abs(ccc(np.array([0.,.5,1]),np.array([0.,.5,1]))-1)<1e-12
    checks=[]
    for f in sorted((P/'representations').glob('*.npz')):
        a=np.load(f);z=a['e']
        assert len(z)==len(l) and np.isfinite(z).all(),f
        assert z.std(0).max()>1e-5,f
        checks.append(dict(method=f.stem,n_eval=len(z),dimensions=z.shape[1],n_reference=len(a['u'])))
    pd.DataFrame(checks).to_csv(P/'representation_inventory.csv',index=False)
    from encode_features import transform
    check_ids=np.concatenate([g.sample(min(32,len(g)),random_state=SEED).index.values for _,g in e.groupby('source')])
    frame=e.loc[check_ids].merge(pd.read_pickle(P/'eval_svd.pkl'),on='id',sort=False)
    errors={}
    for method in ['kmeans_distance32','native_kmeans32','native_pca32','native_barlow32','pca32','ae16','ae32','ae64','dae16','dae32','group_dae32','vae32','family_transformer32','native_raw_dae32','barlow32','glove_to_nrc_mlp_latent32']:
        if not (P/'representations'/f'{method}.npz').exists():continue
        z=transform(frame,method);expected=np.load(P/'representations'/f'{method}.npz')['e'][check_ids]
        err=float(np.max(np.abs(z-expected)));assert np.allclose(z,expected,atol=2e-4),method
        errors[method]=err
    records=[]
    for fn in ['train_tabular.log','train_tokens.log']:
        for line in (P/fn).read_text().splitlines():
            if line.startswith('{'):
                try:records.append(json.loads(line))
                except json.JSONDecodeError:pass
    (P/'training_diagnostics.json').write_text(json.dumps(records,indent=2))
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','joblib','matplotlib']}
    out=dict(unlabeled_rows=len(u),eval_rows=len(e),parts=l.groupby('part').size().to_dict(),
             eval_unique_groups=l.groupby('part').group.nunique().to_dict(),
             no_sentiment_labels_in_feature_inputs=True,no_training_eval_group_overlap=True,
             label_selection_groups_disjoint_from_both_holdouts=True,
             representations=len(checks),encoder_max_absolute_errors=errors,
             eval_id_sha256=hashlib.sha256(e.id.values.tobytes()).hexdigest(),
             python=sys.version,versions=versions,device='local CPU; GPU data transfer not approved')
    (P/'verification.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
    l.groupby(['part','source'])[['V_proxy','A_proxy']].agg(['count','mean','std']).to_csv(P/'target_distributions.csv')
    if (P/'probe_predictions_400.npz').exists():
        p=np.load(P/'probe_predictions_400.npz');key='all342_plus_barlow32__0'
        if key in p:
            errors=[]
            for j,axis in enumerate(['V','A']):
                z=e[['id','source','group','clean_text','log_n_words','nrc_word_coverage','exclamation_present']].copy()
                z['axis']=axis;z['target']=l[axis+'_proxy'];z['predicted']=p[key][:,j]
                z['all342_predicted']=p['all342__0'][:,j]
                if 'all342_plus_native_aux_barlow32__0' in p:z['native_aux_predicted']=p['all342_plus_native_aux_barlow32__0'][:,j]
                z['absolute_error']=np.abs(z.predicted-z.target);errors.append(z[l.part=='mock_test'])
            pd.concat(errors).sort_values('absolute_error',ascending=False).to_csv(P/'error_analysis.csv',index=False)

if __name__=='__main__':main()
