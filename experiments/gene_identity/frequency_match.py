"""Compare an annotated drug to drugs with exactly the same training indication count."""
from src.data import EXTERNAL, REFERENCE_SPLITS, REPEATED_SPLITS, ROOT, RUNS
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import Data

from src.graph import Hetionet
from experiments.gene_identity.transfer import as_profiles, similarities

def matched(disease,y,s,counts):
    hits=[]
    for c in np.flatnonzero(y & (counts>0)):
        comp=s[(counts==counts[c]) & (y==0)]
        if len(comp):
            hits.append(np.mean((s[c]>comp).astype(float)+.5*(s[c]==comp)))
    return dict(disease=disease,eligible=len(hits),positive=int(y.sum()),win_prob=np.mean(hits) if hits else np.nan)

def main():
    data=Data()
    kg=Hetionet(ROOT)
    ext=pd.read_csv(EXTERNAL).query("cohort=='primary_unlabelled_disease'")
    external=sorted(ext.disease_id.unique())
    ids=data.diseases+external
    n=len(data.diseases)
    sim=similarities(as_profiles(kg.edges['DaG'],len(kg.ids),[kg.lookup[x] for x in ids]),n)
    rows=[]
    splits=[REFERENCE_SPLITS,
            *REPEATED_SPLITS]
    for path in splits:
        for split in json.loads(path.read_text()):
            tr,te=[data.disease_indices(split[k]) for k in ('train','test')]
            scores=sim[np.ix_(te,tr)]@data.labels[tr]
            counts=data.labels[tr].sum(axis=0)
            for d,s in zip(te,scores):
                row=matched(data.diseases[d],data.labels[d],s,counts)
                rows.append(dict(row,cohort='internal',partition=path.stem))
    for d,s in zip(external,sim[n:]@data.labels):
        y=np.zeros(len(data.compounds),np.int8)
        y[[data.c_index[c] for c in ext.loc[ext.disease_id==d,'compound_id']]]=1
        rows.append(dict(matched(d,y,s,data.labels.sum(axis=0)),cohort='external',partition='DrugMechDB'))
    frame=pd.DataFrame(rows)
    out=RUNS/'gene_identity/transfer'
    out.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'frequency_matched.csv',index=False)
    print(frame.groupby(['cohort','disease']).win_prob.mean().groupby('cohort').agg(['count','mean']))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
