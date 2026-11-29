from pathlib import Path
import json,copy,re
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent;OLD=P.parent/'selfsupervised_20261128'
VIEWS={
 'glove50_cos':dict(name='GloVe 50',description='Original supplied GloVe means, L2 normalized. All distinct speeches. French uses the authors’ supplied English-space features.'),
 'word64_cos':dict(name='Cached English word SVD 64',description='Rebuilt word TF-IDF/SVD, L2 normalized. French uses the existing translated-text cache. All distinct speeches.'),
 'all_pca32':dict(name='Combined features PCA 32',description='PCA of 214 original numeric features plus 128 rebuilt word/character SVD coordinates. Standardized and clipped before PCA. All distinct speeches.'),
 'native_barlow32_z':dict(name='Native Barlow latent 32',description='Previously trained self-supervised encoder of original features plus native-language SVD. Latent coordinates standardized. All distinct speeches.'),
 'native_fr32_cos':dict(name='Native French SVD 32',description='Earlier native French word TF-IDF/SVD, L2 normalized. All distinct French speeches.'),
 'native_en32_cos':dict(name='Native English SVD 32',description='Earlier native English word TF-IDF/SVD, L2 normalized. All distinct English speeches.'),
 'content_word64_cos':dict(name='Longer speeches in cached word SVD 64',description='Cached English-space word SVD, restricted to speeches with at least 40 word tokens, then L2 normalized.'),
 'content_word64_source_resid_cos':dict(name='Longer speeches with source means removed',description='At least 40 word tokens. Subtract the corresponding parliament’s mean word-SVD vector, then L2 normalize. This removes source means, not all source information.'),
 'topic_fr128_cos':dict(name='Native French topic SVD 128',description='French speeches with at least 40 word tokens. New native word/bigram TF-IDF and 128-dimensional SVD, with a fixed procedural stop list, then L2 normalization. No translations or external models.'),
 'topic_en128_cos':dict(name='Native English topic SVD 128',description='English speeches with at least 40 word tokens. New native word/bigram TF-IDF and 128-dimensional SVD, with a fixed procedural stop list, then L2 normalization. No translations or external models.'),
}
ALG={'kmeans':'Minibatch k-means','kmeans_full':'Full k-means','gmm_diag':'Diagonal GMM','gmm_full':'Full covariance GMM'}

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(c).replace('|','/') for c in row)+' |' for row in rows])

def feature_audit():
    u=pd.read_pickle(OLD/'unlabeled.pkl');t=pd.read_pickle(OLD/'unlabeled_text.pkl');assert np.array_equal(u.id,t.id)
    y=np.load(P/'assignments/all_pca32__kmeans__16.npz')['labels']
    def sample(c,name):
        cols=['id','source','clean_text','native_negations_density','en_negation_density','en_negation_last_third',
            'en_cooperation_density','nrc_hit_count_log','nrc_word_coverage','nrc_V_mean','nrc_A_mean','nrc_D_mean']
        f=u.loc[y==c,cols].copy();f['text_en']=t.loc[y==c,'text_en']
        f.head(80).to_csv(P/f'{name}_examples.csv',index=False);return f
    f=sample(3,'amendment_number');g=sample(10,'floor_lexicon')
    out=dict(amendment_number=dict(n=len(f),en_negation_positive=float((f.en_negation_density>0).mean()),
        native_negation_positive=float((f.native_negations_density>0).mean()),
        cached_support=float(f.text_en.str.contains(r'\bsupport\b',case=False).mean()),
        cached_number_no=float(f.text_en.str.contains(r'\bno\.?\s*\d',case=False).mean()),
        en_cooperation_mean=float(f.en_cooperation_density.mean()),
        number_no_and_en_negation=float((f.text_en.str.contains(r'\bno\.?\s*\d',case=False)&(f.en_negation_density>0)).mean())),
        floor=dict(n=len(g),cached_floor=float(g.text_en.str.contains(r'\bfloor\b',case=False).mean()),
            single_hit=float(np.isclose(g.nrc_hit_count_log,np.log(2)).mean()),
            exact_floor_vad=float((np.isclose(g.nrc_V_mean,.43)&np.isclose(g.nrc_A_mean,.23)&np.isclose(g.nrc_D_mean,.25)).mean()),
            mean_arousal=float(g.nrc_A_mean.mean()),median_arousal=float(g.nrc_A_mean.median())))
    (P/'feature_artifact_audit.json').write_text(json.dumps(out,indent=2))
    keep=['glove50_cos__kmeans_full__32','word64_cos__kmeans_full__32','all_pca32__gmm_diag__32',
        'native_barlow32_z__gmm_diag__64','topic_en128_cos__kmeans_full__32','topic_fr128_cos__kmeans_full__32',
        'topic_en128_cos__kmeans_full__64','topic_fr128_cos__kmeans_full__64']
    assign=u[['id','source']].copy()
    for run in keep:
        view=run.split('__')[0];ix=np.load(P/'views'/f'{view}_indices.npy')
        col=np.full(len(u),-1,dtype='int16');col[ix]=np.load(P/'assignments'/f'{run}.npz')['labels']
        assign[run]=pd.array(np.where(col<0,None,col),dtype='Int16')
    assign.to_csv(P/'selected_assignments.csv.gz',index=False)
    return out

def main():
    d=pd.read_csv(P/'metrics.csv');ann=json.loads((P/'annotations.json').read_text());st=pd.read_csv(P/'cluster_stability.csv')
    profiles={f.stem:json.loads(f.read_text()) for f in sorted((P/'profiles').glob('*.json'))}
    # Self-contained atlas: no network, external scripts, or file fetches.
    slim=copy.deepcopy(profiles)
    for cs in slim.values():
        for c in cs:
            for key in ['central','random','boundary']:
                for e in c[key]:e['text']=e['text'][:1000]
    metricjson=json.loads(d.to_json(orient='records'))
    payload=dict(views=VIEWS,algorithms=ALG,profiles=slim,annotations=ann,
        metrics={r['run']:r for r in metricjson},
        stability={r['view']+'__'+str(r['cluster']):r for r in json.loads(st.to_json(orient='records'))})
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e')
    (P/'cluster_atlas.html').write_text((P/'atlas_template.html').read_text().replace('__PAYLOAD__',data))
    # Complete configuration table, not just the configurations discussed in prose.
    lines=['# All parliamentary speech clustering results','',
        '121 configurations. Each row describes one fitted clustering model. Seed repeats are separate sensitivity checks. Silhouette uses a fixed sample of up to 1,500 fit-disjoint validation rows. Source and length AMI describe associations, not semantic quality. Length is binned into deciles within the view.','',
        'BIC values are comparable only within the same representation and fit sample. All main fits converged. Full covariance GMMs were tested only at k 8 and 16 on three pooled representations.','']
    for view,g in d.groupby('view',sort=True):
        lines+=['## '+VIEWS[view]['name'],'',VIEWS[view]['description'],'',table(
            ['Method','k','Silhouette','Source AMI','Length AMI','Smallest cluster','Effective k','BIC','Seed ARI at k16'],
            [[ALG[r.algorithm],r.k,f'{r.silhouette:.3f}',f'{r.source_ami:.3f}',f'{r.length_ami:.3f}',r.size_min,
              f'{r.effective_k:.1f}',f'{r.bic_fit:.0f}' if pd.notna(r.bic_fit) else '—',
              f'{r.seed_ari_val:.3f}' if pd.notna(r.seed_ari_val) else '—'] for r in g.sort_values(['algorithm','k']).itertuples()]),'']
    rs=pd.read_csv(P/'readout_summary.csv')
    lines+=['## Research readouts using proxy labels','',
        'Hard k-means memberships or GMM posterior probabilities feed a linear ridge. The 200 or 400 proxy training labels are the same five source-balanced draws as the previous study. No cluster was fitted on these targets. CCC is shown after OOF moment calibration fitted only on those labels; values are mean ± SD across draws. Raw CCC and all other statistics are in readout_results.csv. These are exploratory results on reused mock targets, not official validation.','']
    for part in ['mock_test','holdout5k']:
        lines+=['### '+part,'']
        rows=[]
        for name,g in rs[(rs.part==part)&(rs.calibration=='oof_moments')].groupby('method'):
            vals=[]
            for n in [200,400]:
                for axis in ['V','A']:
                    r=g[(g.n_labels==n)&(g.axis==axis)].iloc[0];vals.append(f'{r.ccc_mean:.3f} ± {r.ccc_sd:.3f}')
            rows.append([name]+vals)
        lines+=[table(['Readout','V at 200','A at 200','V at 400','A at 400'],rows),'']
    (P/'ALL_RESULTS.md').write_text('\n'.join(lines))
    # Reviewed cluster catalogue exposes mixed and procedural groups as well as topics.
    lines=['# Reviewed parliamentary speech clusters','',
        'Names are interpretations of keywords plus central and random excerpts. They are not emotion labels. Cluster IDs are local to a configuration. Best Jaccard matches need not be one to one; seed matches average two refits on the same fit-disjoint validation rows. GMM matches use all rows in the view.','']
    for run,names in ann.items():
        lines+=['## '+VIEWS[run.split('__')[0]]['name'],'','Full k means with 32 clusters.','']
        rows=[]
        for c in profiles[run]:
            label=names[str(c['cluster'])];ss=st[(st.view==c['view'])&(st.cluster==c['cluster'])].iloc[0]
            rows.append([c['cluster'],label['title'],label['kind'],c['n'],
                ', '.join(c['source_adjusted_keywords'][:5]),f'{ss.seed_best_jaccard_val:.2f}',f'{ss.gmm_best_jaccard:.2f}'])
        lines += [table(['ID','Interpretation','Type','n','Keywords','Seed Jaccard','GMM Jaccard'],rows),'']
    (P/'SEMANTIC_CATALOG.md').write_text('\n'.join(lines))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    colors={'kmeans':'#8b96a0','kmeans_full':'#2376a2','gmm_diag':'#c96346','gmm_full':'#7d5796'}
    for ax,view in zip(axes.flat,['glove50_cos','word64_cos','all_pca32','native_barlow32_z','topic_en128_cos','topic_fr128_cos']):
        for algo in ALG:
            g=d[(d.view==view)&(d.algorithm==algo)].sort_values('k')
            if len(g):ax.plot(g.k,g.silhouette,'o--' if algo.startswith('gmm') else 'o-',label=ALG[algo],color=colors[algo],ms=4)
        ax.set_title(VIEWS[view]['name'],fontsize=11);ax.set_xscale('log',base=2);ax.set_xticks([4,8,16,32,64,128],['4','8','16','32','64','128']);ax.grid(alpha=.15);ax.set_xlabel('Number of clusters');ax.set_ylabel('Silhouette')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle('Cluster separation depends strongly on the representation',fontsize=15)
    fig.savefig(P/'cluster_sweeps.png',dpi=170);plt.close(fig)
    selected=[('all_pca32','kmeans_full'),('native_barlow32_z','kmeans'),('word64_cos','kmeans_full'),('glove50_cos','kmeans_full'),
        ('native_en32_cos','kmeans_full'),('native_fr32_cos','kmeans_full'),('topic_en128_cos','kmeans_full'),('topic_fr128_cos','kmeans_full')]
    sel=pd.DataFrame([d[(d.view==v)&(d.algorithm==a)&(d.k==32)].iloc[0] for v,a in selected]);ypos=np.arange(len(sel))
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');ax.barh(ypos-.16,sel.source_ami,.3,label='Parliament association',color='#337caf');ax.barh(ypos+.16,sel.length_ami,.3,label='Length association',color='#ca8050')
    ax.set_yticks(ypos,[VIEWS[v]['name'] for v in sel.view]);ax.invert_yaxis();ax.set_xlim(0,.4);ax.set_xlabel('Adjusted mutual information');ax.set_title('Many clusters capture parliament and length',loc='left',fontsize=14);ax.grid(axis='x',alpha=.15);ax.legend(loc='lower right',frameon=False)
    fig.savefig(P/'nuisance_associations.png',dpi=170);plt.close(fig)
    audit=feature_audit()
    nums=dict(configurations=len(d),cluster_profiles=sum(len(v) for v in profiles.values()),
        views=d.view.nunique(),readouts=rs.method.nunique(),feature_artifacts=audit)
    (P/'report_numbers.json').write_text(json.dumps(nums,indent=2))
    print(json.dumps(nums,indent=2))

if __name__=='__main__':main()
