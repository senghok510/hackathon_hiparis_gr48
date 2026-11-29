"""Raw-input controls matched to each semantic pretext's information access."""
from common import *
x,cols,meta,ix,y,folds=load()
for name,prefixes in [
 ('direct_glove_word',('glove_','tfidf_svd_')),
 ('direct_semantics',('glove_','tfidf_svd_','char_tfidf_svd_')),
 ('direct_word_svd',('tfidf_svd_',)),
 ('direct_char_svd',('char_tfidf_svd_',)),
 ('direct_glove_nrc',('glove_','nrc_'))]:
    idx=[i for i,c in enumerate(cols) if c.startswith(prefixes)]
    probe(name,x[:,idx],ix,y,folds)
print('MATCHED CONTROLS COMPLETE',flush=True)
