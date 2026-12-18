"""Perturb donor assignment, retaining drug counts and complete indication lists."""
from src.data import EXTERNAL, REFERENCE_SPLITS, ROOT, RUNS
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import Data

from src.graph import Hetionet
from experiments.gene_identity.transfer import as_profiles, similarities, record
from experiments.gene_identity.summarize import contrasts, METRICS

def main():
    data=Data()
    kg=Hetionet(ROOT)
    ext=pd.read_csv(EXTERNAL).query("cohort=='primary_unlabelled_disease'")
    external=sorted(ext.disease_id.unique())
    ids=data.diseases+external
    n=len(data.diseases)
    sim=similarities(as_profiles(kg.edges['DaG'],len(kg.ids),[kg.lookup[d] for d in ids]),n)
    yext=np.zeros((len(external),len(data.compounds)),np.int8)
    for row in ext.itertuples():
        yext[external.index(row.disease_id),data.c_index[row.compound_id]]=1
    runs=[]
    for sp in json.loads((REFERENCE_SPLITS).read_text()):
        tr,te=[data.disease_indices(sp[k]) for k in ('train','test')]
        runs.append(('internal',sp['fold'],tr,te,data.labels[te]))
    runs.append(('external',-1,np.arange(n),np.arange(n,len(ids)),yext))
    rows=[]
    changes=[]
    for cohort,fold,tr,te,y in runs:
        donors=data.labels[tr]
        counts=donors.sum(axis=0)
        bands=np.digitize(donors.sum(axis=1),[2,4,8,16])
        for draw in [-1,*range(6100,6120)]:
            order=np.arange(len(tr))
            if draw>=0:
                rng=np.random.default_rng([draw,fold+1])
                for band in np.unique(bands):
                    index=np.flatnonzero(bands==band)
                    order[index]=rng.permutation(index)
            perm=donors[order]
            np.testing.assert_array_equal(perm.sum(axis=0),counts)
            np.testing.assert_array_equal(bands,bands[order])
            changes.append(dict(cohort=cohort,fold=fold,draw=draw,moved=(order!=np.arange(len(tr))).mean()))
            record(rows,cohort,'reference' if fold>=0 else 'DrugMechDB',fold,
                   'real' if draw<0 else 'shuffle',draw,[ids[i] for i in te],y,sim[np.ix_(te,tr)]@perm,counts>0)
    out=RUNS/'gene_identity/transfer'
    out.mkdir(parents=True, exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'donor_per_disease.csv',index=False)
    pd.DataFrame(changes).to_csv(out/'donor_audit.csv',index=False)
    res=[]
    for cohort,g in frame.groupby('cohort'):
        per=g.groupby(['disease','arm'],as_index=False)[METRICS].mean()
        res.extend(contrasts(per,cohort,[('real','shuffle')]))
    pd.DataFrame(res).to_csv(out/'donor_contrasts.csv',index=False)
    print(frame.groupby(['cohort','arm'])[METRICS].mean().to_string())
    print(pd.DataFrame(res).round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
