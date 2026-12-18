"""Construct label-free query views and held-out disease splits."""
from src.data import DATA, EXTERNAL, ROOT, RUNS
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.data import Data

from src.graph import Hetionet

OUT=RUNS/'shortlist'
BUDGETS=(1,5,10,20,0)
DRAWS=range(4)

def unitrows(x):
    return x/np.maximum(np.max(x,axis=1,keepdims=True),1e-12)

class Study:
    def __init__(self):
        base=Data()
        kg=Hetionet(ROOT)
        self.drugs=base.compounds
        ext=pd.read_csv(EXTERNAL).query("cohort=='primary_unlabelled_disease'")
        self.ids=base.diseases+sorted(ext.disease_id.unique())
        self.y=np.zeros((len(self.ids),len(self.drugs)),np.int8)
        self.y[:77]=base.labels
        for row in ext.itertuples():
            self.y[self.ids.index(row.disease_id),base.c_index[row.compound_id]]=1
        assert self.y[:77].sum()==755 and self.y[77:].sum()==98
        n=len(kg.ids)
        def sub(rel,ids):
            edges=kg.edges[rel]
            return sparse.csr_matrix((np.ones(len(edges)),edges.T),shape=(n,n))[[kg.lookup[i] for i in ids]]
        self.profiles=sub('DaG',self.ids)
        self.targets=sub('CbG',self.drugs)
        self.drug_names=[kg.names[kg.lookup[x]] for x in self.drugs]
        self.disease_names=[kg.names[kg.lookup[x]] for x in self.ids]
        self.node_names=kg.names
        self.node_ids=kg.ids
        self.q={}
        self.raw={}
        self.scaled={}
        self.priority=[]
        for d in range(len(self.ids)):
            order=np.random.default_rng([1919,d]).permutation(len(self.drugs))
            self.priority.append(np.argsort(order))
        targetdegree=np.asarray(self.targets.sum(axis=0)).ravel()
        for draw in DRAWS:
            orders=[np.random.default_rng([8510+draw,d]).permutation(self.profiles[d].indices) for d in range(len(self.ids))]
            for b in BUDGETS:
                if b==0 and draw: continue
                genes=[a[:b] if b else a for a in orders]
                rows=np.repeat(np.arange(len(genes)),[len(a) for a in genes])
                cols=np.concatenate(genes)
                q=sparse.csr_matrix((np.ones(len(cols)),(rows,cols)),shape=self.profiles.shape)
                key=b,draw
                self.q[key]=q
                raw=(q@self.targets.T).toarray()
                self.raw[key]=raw
                self.scaled[key]=np.stack([unitrows(raw),unitrows((q.multiply(1/np.sqrt(np.maximum(targetdegree,1)))@self.targets.T).toarray()),
                       np.broadcast_to(np.log1p(self.targets.getnnz(axis=1))/6,raw.shape)],axis=-1).astype('float32')
        lookup=json.loads((DATA/'embeddings/entity_id_to_embedding_index.json').read_text())
        v=np.load(DATA/'embeddings/biolinkbert_candidate_embeddings.npy')
        self.dt=v[[lookup[i] for i in self.ids]]
        self.ct=v[[lookup[i] for i in self.drugs]]
        saved = json.loads((DATA / 'splits/shortlist.json').read_text(encoding='utf-8'))
        self.splits = [
            (split['split'], *(np.array([self.ids.index(i) for i in split[key]], dtype=int)
                                for key in ('train', 'validation', 'test')))
            for split in saved
        ]

    def transfer(self, donors):
        # The self-contribution is removed before multiplying by the training labels.
        x=self.profiles[donors]
        weight=1/np.sqrt(np.maximum(np.asarray(x.sum(axis=0)).ravel(),1))
        refs=normalize(x.multiply(weight))
        out={}
        for key,q in self.q.items():
            sims=(normalize(q.multiply(weight))@refs.T).toarray()
            sims[donors,np.arange(len(donors))]=0
            scores=sims@self.y[donors]
            out[key]=np.round(unitrows(scores),12)
        return out
