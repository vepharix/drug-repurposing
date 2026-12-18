"""List the exact external positives, ranks and target evidence behind the coverage counts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .design import Study, OUT
from .evaluate import rank

def main():
    st=Study()
    split,tr,_,te=st.splits[-1]
    assert split=='external'
    a=st.transfer(tr)[0,0]; target=st.raw[0,0]
    freq=st.y[tr].sum(0)
    rows=[]
    for d in te:
        prior=st.priority[d]
        ao,al,ah,order=rank(a[d],np.zeros(len(prior)),prior)
        to,tl,th,tor=rank(target[d],np.zeros(len(prior)),prior)
        keep=list(order[:15])
        keep += [i for i in tor if target[d,i]>0 and i not in keep][:5]
        keep += [i for i in order if i not in keep][:20-len(keep)]
        for i in np.flatnonzero(st.y[d]):
            shared=np.intersect1d(st.profiles[d].indices,st.targets[i].indices)
            rows.append(dict(疾病=st.disease_names[d],药物=st.drug_names[i],疾病ID=st.ids[d],药物ID=st.drugs[i],
                参考疾病中用药次数=int(freq[i]),迁移名次=int(ao[i]),迁移并列起点=int(al[i]),迁移并列终点=int(ah[i]),
                共同基因数=len(shared),共同基因='|'.join(st.node_names[g] for g in shared),靶点单排名次=int(to[i]),
                靶点名次下界=int(tl[i]),靶点名次上界=int(th[i]),靶点单排入围=int(to[i]<=20),
                保留十五席方案名次=keep.index(i)+1 if i in keep else '',保留十五席入围=int(i in keep)))
    df=pd.DataFrame(rows).sort_values(['靶点单排入围','疾病','靶点单排名次'],ascending=[False,True,True])
    assert len(df)==98 and df.靶点单排入围.sum()==23 and df.保留十五席入围.sum()==8
    assert ((df.参考疾病中用药次数==0)&(df.靶点单排入围==1)).sum()==22
    destination = OUT / 'external_ranks.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False, encoding='utf-8-sig')
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
