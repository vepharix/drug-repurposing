"""Weighted disease–gene similarity and treatment transfer."""
import numpy as np
from sklearn.preprocessing import normalize


def transfer_scores(profiles,labels,training_rows,specificity=False):
    x=profiles.astype(float)
    if specificity:
        degree=np.asarray(x.sum(axis=0)).ravel()
        x=x.multiply(1/np.sqrt(np.maximum(degree,1)))
    x=normalize(x,axis=1)
    similarities=(x@x[training_rows].T).toarray()
    return similarities@labels[training_rows]/np.maximum(similarities.sum(axis=1,keepdims=True),1e-15)
