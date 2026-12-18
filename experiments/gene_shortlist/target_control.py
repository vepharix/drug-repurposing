"""Reference ranking by raw drug target overlap alone, including tied baselines."""
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from .design import Study,OUT
from .evaluate import rank

def run():
    st=Study()
    rows=[]
    for split,tr,_,te in st.splits:
        seen=st.y[tr].any(axis=0)
        for (b,draw),scores in st.raw.items():
            for d in te:
                s=scores[d]
                pos,lo,hi,order=rank(s,np.zeros_like(s),st.priority[d])
                y=st.y[d].astype(bool)
                top=order[:20]
                p=np.clip((21-lo)/(hi-lo+1),0,1)
                rows.append([split,b,draw,st.ids[d],y[top].sum(),(y[top]&~seen[top]).sum(),p[y].sum(),p[y&~seen].sum(),(np.cumsum(y[order])[hi[y]-1]/hi[y]).mean()])
    pd.DataFrame(rows,columns='split budget draw disease hits hits_unseen expected_hits expected_unseen ap'.split()).to_csv(OUT/'target_control.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
