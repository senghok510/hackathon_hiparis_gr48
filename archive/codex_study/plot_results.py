"""Render experiment comparisons from frozen result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def make_plots(p):
    p=Path(p);r=pd.read_csv(p/'results.csv');core=r[~r.name.str.contains('_n200_|_n400_|_n622_')].set_index('name');summary=pd.read_csv(p/'learning_curve_summary.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    labels={
        'ensemble_manual_oof_simplex':'Manual OOF ensemble','ensemble_direct_trees':'Ridge and tree ensemble',
        'direct_extra_trees':'Extra Trees on all features','direct_all':'Ridge on all features',
        'augment_all_ssl_semantics_to_nrc_context':'All features plus NRC pretext',
        'ssl_semantics_to_all_derived_predicted_features':'Predicted feature vector 164',
        'ssl_semantics_to_all_derived':'Multitask pretext latent 64','direct_glove_word':'GloVe and word SVD inputs',
        'rbf_dae32':'Denoising AE 32 with RBF head','pca_all_64':'PCA 64','dae64':'Denoising AE 64',
        'scarf32':'Contrastive latent 32','dae32':'Denoising AE 32',
        'token_nrc32':'Token NRC pretext 32','token_dae32':'Token denoising AE 32',
        'zero_shot_nrc_mean':'NRC means, no manual labels',
    }
    shown=core.loc[list(labels)].sort_values('ccc_mean');fig,ax=plt.subplots(figsize=(10.5,8));yy=np.arange(len(shown))
    ax.hlines(yy,shown.ccc_V,shown.ccc_A,color='#b6c0c9',lw=2)
    ax.scatter(shown.ccc_V,yy,color='#197f88',s=40,label='Valence',zorder=3);ax.scatter(shown.ccc_A,yy,color='#c05b2d',s=40,label='Arousal',zorder=3)
    ax.set_yticks(yy,[labels[n] for n in shown.index]);ax.set_xlim(0,.92);ax.set_xlabel("Lin's CCC after bounded moment matching");ax.grid(axis='x',alpha=.2);ax.legend(loc='lower right')
    ax.set_title('proxy validation across feature and latent methods',loc='left',fontweight='bold',pad=18)
    fig.text(.02,.012,'3,728 validation excerpts. Supervised heads use 622 manual annotations.',fontsize=8)
    fig.tight_layout(rect=(0,.03,1,1));fig.savefig(p/'comparison.png',dpi=180);plt.close(fig)
    curve_labels={'direct_all':'Ridge on all features','scarf32':'Contrastive latent 32','pca_all_32':'PCA 32','dae32':'Denoising AE 32','ssl_semantics_to_nrc_context':'NRC pretext latent 32','token_nrc32':'Token NRC pretext 32'}
    fig,ax=plt.subplots(figsize=(9,6.3))
    for name,label in curve_labels.items():
        d=summary[summary.base.eq(name)].sort_values('n');ax.errorbar(d.n,d.ccc_mean,yerr=d.subset_sd.fillna(0),marker='o',capsize=3,label=label)
    ax.set_xticks([200,400,622]);ax.set_xlabel('Manual annotations used');ax.set_ylabel('Mean CCC on rescaled proxy targets');ax.grid(alpha=.2)
    ax.set_title('Label budget comparison with ridge alpha fixed at 100',loc='left',fontweight='bold',pad=18)
    ax.legend(fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.90,bottom=.29)
    fig.text(.02,.015,'Error bars: SD across three random subsets at 200 and 400 labels. The 622-label fit uses all annotations.',fontsize=8)
    fig.savefig(p/'learning_curves.png',dpi=180);plt.close(fig)

if __name__=='__main__':make_plots(Path(__file__).resolve().parent)
