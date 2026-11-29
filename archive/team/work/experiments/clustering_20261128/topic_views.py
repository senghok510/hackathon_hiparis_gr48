"""Native topic spaces with procedural vocabulary removed; no translation/model API."""
from pathlib import Path
import json
import numpy as np,pandas as pd,joblib
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from profile_clusters import FR_STOP
from sweep import balanced_split

P=Path(__file__).resolve().parent;OLD=P.parent/'selfsupervised_20261128';SEED=20261128
EN_PROC='hon honourable honorable right gentleman gentlemen gentlewoman gentlewomen lady friend friends speaker president madam chairman chair senator senators senate congress house congressional parliament parliamentary amendment amendments amended bill bills legislation legislative act motion motions unanimous consent yield yielding minute minutes time question questions answer answers government minister ministers secretary state committee committees thank thanks asked given permission revise extend remarks floor colleague colleagues debate debates today going think know want say said agree agreed yes mr mrs ms'.split()
FR_PROC='monsieur madame messieurs mesdames président présidente rapporteur rapporteure chers chères collègues collègue parlement assemblée sénat amendement amendements rectifié rectifiés rectifiée rectifiées bis ter quater commission commissions gouvernement ministre ministres secrétaire état article articles alinéa alinéas loi lois projet proposition code mot mots texte textes rédaction rédiger rédigé présentée présenté présentés présentées libellé mm mmes mme parole soutenir présenter donne voix vote votes voté adopté adoptée retiré retire maintenu défendu avis favorable défavorable merci remercie question questions réponse réponses débat débats dire dit faire bien peut faut hui aujourd'.split()

def main():
    u=pd.read_pickle(OLD/'unlabeled.pkl')
    ci=np.load(P/'views/content_word64_cos_indices.npy');fr=u.source.isin(['assemblee','senat']).to_numpy()
    for lg in ['fr','en']:
        ix=ci[fr[ci] if lg=='fr' else ~fr[ci]];src=u.source.to_numpy()[ix]
        fit,val=balanced_split(src)
        stops=sorted(set(ENGLISH_STOP_WORDS if lg=='en' else FR_STOP)|set(EN_PROC if lg=='en' else FR_PROC))
        vec=TfidfVectorizer(stop_words=stops,ngram_range=(1,2),min_df=10,max_df=.4,max_features=30000,
            sublinear_tf=True,lowercase=True,token_pattern=r'(?u)\b[^\W\d_]{3,}\b',dtype=np.float32)
        texts=u.clean_text.iloc[ix].to_numpy();vec.fit(texts[fit]);t=vec.transform(texts)
        svd=TruncatedSVD(128,n_iter=7,random_state=SEED).fit(t[fit])
        x=normalize(svd.transform(t));name=f'topic_{lg}128_cos'
        np.save(P/'views'/f'{name}.npy',x.astype('float32'));np.save(P/'views'/f'{name}_indices.npy',ix)
        joblib.dump(dict(vectorizer=vec,svd=svd),P/'models'/f'{name}_vectorizer.joblib')
        meta=dict(kind='native_topic',language=lg,minimum_words=40,normalize=True,dimensions=128,
            vocabulary=len(vec.vocabulary_),fit_n=len(fit),val_n=len(val),stop_words=stops,
            explained_variance=float(svd.explained_variance_ratio_.sum()),seed=SEED)
        (P/'views'/f'{name}.json').write_text(json.dumps(meta,indent=2))
        print(name,len(ix),meta['vocabulary'],meta['explained_variance'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
