"""Post-hoc protected shortlist and degree-preserving drug target rewires."""
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from .design import Study,OUT
from .evaluate import rank
from src.graph import rewire_bipartite

def run():
    st=Study()
    rows=[];nr=[];swaps=[]
    for split,tr,_,te in st.splits:
        priors=st.transfer(tr)
        unseen=~st.y[tr].any(0)
        for key,a in priors.items():
            for d in te:
                pri=st.priority[d]
                base=np.lexsort((pri,-a[d]))
                tar=st.raw[key][d]
                top=np.lexsort((pri,-tar))
                keep=list(base[:15])
                keep+= [i for i in top if tar[i]>0 and i not in keep][:5]
                keep+= [i for i in base if i not in keep][:20-len(keep)]
                assert len(set(keep))==20
                y=st.y[d].astype(bool)
                plus=np.array(sorted(set(keep)-set(base[:20])),int)
                minus=np.array(sorted(set(base[:20])-set(keep)),int)
                rows.append([split,*key,st.ids[d],y[keep].sum(),(y&unseen)[keep].sum(),y[plus].sum(),
                            y[minus].sum(),(y&unseen)[plus].sum()])
    pd.DataFrame(rows,columns='split budget draw disease hits hits_unseen gained lost gain_unseen'.split()).to_csv(OUT/'protected15_5.csv',index=False)
    edges=np.column_stack(st.targets.nonzero())
    for seed in [-1,*range(9100,9120)]:
        pairs=edges
        if seed!=-1:
            pairs,info=rewire_bipartite(edges,seed)
            swaps.append(dict(seed=seed,**info))
        matrix=sparse.csr_matrix((np.ones(len(pairs)),pairs.T),shape=st.targets.shape)
        scores=(st.profiles@matrix.T).toarray()
        for split,tr,_,te in st.splits:
            if not(split.startswith('ref') or split=='external'):continue
            unseen=~st.y[tr].any(0)
            for d in te:
                s=scores[d]
                _,lo,hi,_=rank(s,np.zeros_like(s),st.priority[d])
                p=np.clip((21-lo)/(hi-lo+1),0,1)
                y=st.y[d].astype(bool)
                nr.append([split,seed,st.ids[d],p[y].sum(),p[y&unseen].sum()])
    pd.DataFrame(nr,columns='split rewire disease expected_hits expected_unseen'.split()).to_csv(OUT/'target_null.csv',index=False)
    pd.DataFrame(swaps).to_csv(OUT/'target_swap_audit.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
