"""Degree-matched controls, fixed donor query thinning and cross-resource evaluation."""
from src.data import DATA, EXTERNAL, REFERENCE_SPLITS, REPEATED_SPLITS, ROOT, RUNS
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src.data import Data
from src.evaluation import digest, expected_topk, per_disease_metrics, write_json
from src.baselines import transfer_scores
from src.graph import Hetionet, rewire_bipartite
HERE=Path(__file__).resolve().parent
OUT=RUNS/'gene_identity/transfer'

def as_profiles(pairs, n, indices):
    matrix=sparse.csr_matrix((np.ones(len(pairs)),pairs.T),shape=(n,n))
    return matrix[indices]

def similarities(profiles, donor_count, query=None):
    weights=1/np.sqrt(np.maximum(np.asarray(profiles[:donor_count].sum(axis=0)).ravel(),1))
    donor=normalize(profiles[:donor_count].multiply(weights),axis=1)
    if query is None:
        query=profiles
    return (normalize(query.multiply(weights),axis=1)@donor.T).toarray()

def thin(profiles, fraction, seed):
    rng=np.random.default_rng(seed)
    kept=profiles.copy()
    for i in range(kept.shape[0]):
        left,right=kept.indptr[i:i+2]
        order=rng.permutation(right-left)
        kept.data[left+order[int(np.ceil((right-left)*fraction)):]]=0
    kept.eliminate_zeros()
    return kept

def record(rows, cohort, partition, fold, arm, draw, ids, labels, scores, seen):
    m=per_disease_metrics(labels,scores)
    for j,(disease,y,s) in enumerate(zip(ids,labels,scores)):
        unseen=y.astype(bool)&~seen
        reachable=y.astype(bool)&(s>0)
        rows.append(dict(cohort=cohort,partition=partition,fold=fold,arm=arm,draw=draw,disease=disease,
                         ap=m['ap'][j],recall20=m['recall_at_20'][j],positive=int(y.sum()),seen=int(y[seen].sum()),
                         positive_score=int(reachable.sum()),unseen_recall20=expected_topk(unseen,s,20)[0] if unseen.any() else np.nan))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=Data()
    kg=Hetionet(ROOT)
    ext=pd.read_csv(EXTERNAL).query("cohort=='primary_unlabelled_disease'")
    external_ids=sorted(ext.disease_id.unique())
    combined=data.diseases+external_ids
    assert len(external_ids)==13 and len(ext)==98 and len(set(combined))==len(combined)
    yext=np.zeros((13,len(data.compounds)),dtype=int)
    for row in ext.itertuples():
        assert row.overlaps_training_pair==0
        yext[external_ids.index(row.disease_id),data.c_index[row.compound_id]]=1
    assert yext.sum()==98
    inputs=[REFERENCE_SPLITS]
    inputs.extend(REPEATED_SPLITS)
    folds=[]
    for p in inputs:
        name='reference' if p==inputs[0] else p.stem
        group=json.loads(p.read_text())
        assert sorted(d for f in group for d in f['test'])==sorted(data.diseases)
        for f in group:
            tr,te=[data.disease_indices(f[k]) for k in ('train','test')]
            assert set(tr).isdisjoint(te)
            folds.append((name,f['fold'],tr,te))
    inds=[kg.lookup[d] for d in combined]
    n=len(data.diseases)
    original=kg.edges['DaG']
    rows=[]
    audits={}
    def evaluate(sim,arm,draw,only_reference=False):
        for part,f,tr,te in folds:
            if only_reference and part!='reference':
                continue
            y=data.labels[tr]
            score=np.tile(y.sum(axis=0),(len(te),1)) if sim is None else sim[np.ix_(te,tr)]@y
            record(rows,'internal',part,f,arm,draw,[data.diseases[i] for i in te],data.labels[te],score,y.any(axis=0))
        if not only_reference:
            score=np.tile(data.labels.sum(axis=0),(len(external_ids),1)) if sim is None else sim[n:]@data.labels
            record(rows,'external','DrugMechDB',-1,arm,draw,external_ids,yext,score,data.labels.any(axis=0))
    evaluate(None,'popularity',-1)
    profiles=as_profiles(original,len(kg.ids),inds)
    sim=similarities(profiles,n)
    evaluate(sim,'real',-1)
    for draw in range(4100,4120):
        shuffled,audits[draw]=rewire_bipartite(original,draw)
        altered=as_profiles(shuffled,len(kg.ids),inds)
        evaluate(similarities(altered,n),'rewire',draw)
    for draw in range(5100,5108):
        for frac in (.25,.5):
            masked=thin(profiles,frac,draw)
            evaluate(similarities(profiles,n,query=masked),f'query{int(frac*100)}',draw,True)
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(['cohort','partition','arm','draw','disease']).any()
    # Check reference AP and rank tie handling against the existing implementation.
    _,_,tr,te=folds[0]
    native=transfer_scores(profiles[:n],data.labels,tr,True)
    check=per_disease_metrics(data.labels[te],native[te])
    ref=frame.query("partition=='reference' and fold==0 and arm=='real'")
    np.testing.assert_allclose(ref.ap,check['ap'],atol=1e-10)
    np.testing.assert_allclose(ref.recall20,check['recall_at_20'],atol=1e-10)
    frame.to_csv(OUT/'per_disease.csv',index=False)
    extra=[EXTERNAL,HERE/'PROTOCOL.md',Path(__file__),DATA/'hetionet/hetionet-v1.0-edges.sif.gz',
           DATA/'labels/ctd_positive_pairs.tsv',ROOT/'src/graph.py']
    write_json(OUT/'audit.json',{'degree_preserved':True,'rewires':audits,'inputs':{str(p.relative_to(ROOT)):digest(p) for p in inputs+extra},
                                 'external_diseases_without_gene_links':np.array(external_ids)[np.asarray(profiles[n:].sum(axis=1)).ravel()==0].tolist(),
                                 'rows':len(frame)})
    print(frame.groupby(['cohort','arm'])[['ap','recall20']].mean().to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
