"""Post-hoc control for the high proportion of gains among previously used drugs."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .design import OUT,Study,BUDGETS
from .evaluate import WEIGHTS,validation,rank

def run():
    st=Study()
    choices=pd.read_csv(OUT/'validation_choices.csv')
    rows=[]
    for split,tr,va,te in st.splits[:5]:
        priors=st.transfer(tr)
        f=np.log1p(st.y[tr].sum(0))
        f/=f.max()
        for b in BUDGETS:
            alpha=choices.query("split==@split and budget==@b").iloc[0].alpha
            keys=[key for key in priors if key[0]==b]
            prior=np.concatenate([priors[k][va]+alpha*st.scaled[k][va,:,0].astype(float) for k in keys])
            y=np.tile(st.y[va],(len(keys),1))
            beta=max(WEIGHTS,key=lambda w:validation(y,prior+w*f))
            for k in keys:
                for d in te:
                    a=priors[k][d]
                    s=a+alpha*st.scaled[k][d,:,0].astype(float)+beta*f
                    for m,s1,s2 in [('P',s,np.zeros_like(s)),('P_tie',a,f),('frequency',f,np.zeros_like(f))]:
                        rank_,lo,hi,o=rank(s1,s2,st.priority[d])
                        truth=st.y[d].astype(bool)
                        ap=(np.cumsum(truth[o])[hi[truth]-1]/hi[truth]).mean()
                        rows.append([split,b,k[1],st.ids[d],m,beta,truth[o[:20]].sum(),ap])
    pd.DataFrame(rows,columns='split budget draw disease method beta hits ap'.split()).to_csv(OUT/'frequency_control.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
