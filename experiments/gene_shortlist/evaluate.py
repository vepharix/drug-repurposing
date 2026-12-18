"""Paired top-20 ledgers, validation choices and single-factor perturbations."""
import csv
import gzip
import json
from collections import Counter
from itertools import combinations
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
from .design import Study,OUT,BUDGETS,DRAWS
from .network import SEEDS,fingerprint

WEIGHTS=(0.,.15,.5,1.5)
METHODS=('A','B','C','D','E')

def rank(s,secondary,priority):
    order=np.lexsort((priority,-secondary,-s))
    a,b=s[order],secondary[order]
    starts=np.r_[0,np.flatnonzero((np.diff(a)!=0)|(np.diff(b)!=0))+1]
    ends=np.r_[starts[1:],len(s)]
    pos=np.empty(len(s),int);pos[order]=np.arange(len(s))
    size=ends-starts
    return pos+1,np.repeat(starts+1,size)[pos],np.repeat(ends,size)[pos],order

def ap_for(y,s):
    # All tied candidates contribute at the precision at the end of their tie group.
    order=np.argsort(-s,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(s[order])!=0)+1,len(s)]
    tp=np.cumsum(y[order])[ends-1]
    return ((tp/ends)*np.diff(np.r_[0,tp])).sum()/tp[-1]

def validation(y,matrix):
    return np.mean([ap_for(row,s) for row,s in zip(y,matrix)])

def parameters(st,va,b,p,net,history):
    if not len(va):
        return Counter(history[b]).most_common(1)[0][0]
    keys=[k for k in p if k[0]==b]
    base=np.concatenate([p[k][va] for k in keys])
    tar=np.concatenate([st.scaled[k][va,:,0] for k in keys]).astype(float)
    y=np.tile(st.y[va],(len(keys),1))
    alpha=max(WEIGHTS,key=lambda a:validation(y,base+a*tar))
    c=base+alpha*tar
    choices=[]
    for rule in ('fixed','late'):
        ns=[np.concatenate([n[f'b{b}_d{k[1]}_{rule}'][:len(va)] for k in keys]).astype(float) for n in net]
        for beta in WEIGHTS:
            result=np.mean([validation(y,c+beta*s) for s in ns])
            choices.append((round(result,12),-beta,rule=='fixed',beta,rule))
    *_,beta,rule=max(choices)
    return alpha,beta,rule

def details(model,a,t,raw,n,alpha,beta):
    zero=np.zeros_like(a)
    if model=='A':return a,zero
    if model=='B':return a,raw
    if model=='C':return a+alpha*t,zero
    if model=='D':return a+alpha*t+beta*n,zero
    return a,n

def run():
    st=Study()
    results=[]; choices=[]; stable=[]; genes=[]; splitlog=[]
    history={b:[] for b in BUDGETS}
    np.testing.assert_allclose(ap_for(np.array([1,0,1]),np.array([.5,.5,0])),average_precision_score([1,0,1],[.5,.5,0]))
    poscols='split budget draw seed disease drug method known base_score primary secondary neural overlap target_rank_min target_rank_max base_rank base_min base_max rank rank_min rank_max reference_count change entry shared_genes'.split()
    topcols='split budget draw seed disease method rank drug known'.split()
    with gzip.open(OUT/'drug_audit.csv.gz','wt',encoding='utf-8',newline='') as fp,gzip.open(OUT/'top20.csv.gz','wt',encoding='utf-8',newline='') as ft:
        pw,tw=csv.writer(fp),csv.writer(ft)
        pw.writerow(poscols);tw.writerow(topcols)
        for z,(split,tr,va,te) in enumerate(st.splits):
            assert not (set(tr)&set(te) or set(tr)&set(va) or set(te)&set(va))
            splitlog.append(dict(split=split,train=[st.ids[i] for i in tr],validation=[st.ids[i] for i in va],test=[st.ids[i] for i in te]))
            pr=st.transfer(tr)
            sub=np.sort(np.random.default_rng([9931,z]).choice(tr,size=3*len(tr)//4,replace=False))
            less=st.transfer(sub) if split.startswith('ref') else None
            freq=st.y[tr].sum(axis=0)
            net=[]
            for seed in SEEDS:
                with np.load(OUT/'network'/f'{split}_{seed}.npz') as ar:
                    assert str(ar['signature'])==fingerprint()
                    np.testing.assert_array_equal(ar['ids'],np.r_[va,te])
                    net.append({k:ar[k] for k in ar.files if k.startswith('b')})
            for budget in BUDGETS:
                alpha,beta,rule=parameters(st,va,budget,pr,net,history)
                if split.startswith('ref'):history[budget].append((alpha,beta,rule))
                choices.append(dict(split=split,budget=budget,alpha=alpha,beta=beta,checkpoint=rule))
                lists={}
                for draw in (DRAWS if budget else [0]):
                    key=budget,draw
                    for j,d in enumerate(te):
                        qgenes=st.q[key][d].indices
                        genes.append(dict(split=split,disease=st.ids[d],budget=budget,draw=draw,count=len(qgenes),
                                          genes='|'.join(st.node_ids[i] for i in qgenes)))
                        a=pr[key][d]
                        t=st.scaled[key][d,:,0].astype(float)
                        raw=st.raw[key][d]
                        prior=st.priority[d]
                        base,blo,bhi,bo=rank(a,np.zeros_like(a),prior)
                        baseline=base<=20
                        y=st.y[d].astype(bool)
                        known=np.flatnonzero(y)
                        _,tl,th,_=rank(raw,np.zeros_like(a),prior)
                        shared={i:'|'.join(st.node_names[g] for g in np.intersect1d(qgenes,st.targets[i].indices)) for i in known}
                        for h,seed in enumerate(SEEDS):
                            neural=net[h][f'b{budget}_d{draw}_{rule}'][len(va)+j].astype(float)
                            for method in METHODS:
                                s,secondary=details(method,a,t,raw,neural,alpha,beta)
                                pos,lo,hi,order=rank(s,secondary,prior)
                                top=order[:20];mask=pos<=20
                                if method in ('B','E'):
                                    assert (a[top].min()>=a[bo[19]])
                                gain=mask&~baseline&y; loss=~mask&baseline&y
                                hit=(mask&y).sum();positive=y.sum()
                                prob=np.clip((21-lo)/(hi-lo+1),0,1)
                                cumsum=np.cumsum(y[order])
                                ap=(cumsum[hi[known]-1]/hi[known]).mean()
                                assert hit==(baseline&y).sum()+gain.sum()-loss.sum()
                                results.append([split,budget,draw,seed,st.ids[d],method,len(qgenes),hit,gain.sum(),loss.sum(),
                                    prob[known].sum(),ap,hit/positive,(gain&(freq==0)).sum(),(gain&(freq>0)&(a==0)).sum(),
                                    (gain&(a>0)).sum(),(gain&(blo<=20)&(bhi>20)).sum(),(gain&(blo>20)).sum(),(mask&y&(freq==0)).sum(),
                                    (loss&(freq==0)).sum(),positive])
                                for i in known:
                                    ch='gained' if gain[i] else 'lost' if loss[i] else 'kept' if mask[i] else 'outside'
                                    source=('boundary' if blo[i]<=20 else 'below') if gain[i] else ''
                                    pw.writerow([split,budget,draw,seed,st.ids[d],st.drugs[i],method,1,round(a[i],9),round(s[i],9),
                                        round(secondary[i],9),round(neural[i],6),int(raw[i]),tl[i],th[i],base[i],blo[i],bhi[i],
                                        pos[i],lo[i],hi[i],int(freq[i]),ch,source,shared[i]])
                                tw.writerows((split,budget,draw,seed,st.ids[d],method,k,st.drugs[i],int(y[i])) for k,i in enumerate(top,1))
                                if split.startswith('ref'):
                                    members=set(top)
                                    lists[d,method,seed,draw]=members
                                    ss,sec=details(method,less[key][d],t,raw,neural,alpha,beta)
                                    other=set(np.lexsort((prior,-sec,-ss))[:20])
                                    stable.append([split,budget,st.ids[d],method,'donors',len(members&other)])
                if split.startswith('ref'):
                    for d in te:
                        for method in METHODS:
                            draws=list(DRAWS) if budget else [0]
                            for draw in draws:
                                stable.append([split,budget,st.ids[d],method,'init',len(lists[d,method,17,draw]&lists[d,method,29,draw])])
                            for seed in SEEDS:
                                for i,j in combinations(draws,2):
                                    stable.append([split,budget,st.ids[d],method,'genes',len(lists[d,method,seed,i]&lists[d,method,seed,j])])
            print('evaluated',split,flush=True)
    names='split budget draw seed disease method published hits gained lost expected_hits ap recall20 gain_unseen gain_seen_zero gain_positive gain_boundary gain_below hits_unseen lost_unseen positives'.split()
    pd.DataFrame(results,columns=names).to_csv(OUT/'results.csv.gz',index=False)
    pd.DataFrame(stable,columns=['split','budget','disease','method','factor','common20']).to_csv(OUT/'stability.csv.gz',index=False)
    pd.DataFrame(choices).to_csv(OUT/'validation_choices.csv',index=False)
    pd.DataFrame(genes).to_csv(OUT/'visible_genes.csv.gz',index=False)
    pd.DataFrame({'drug':st.drugs,'name':st.drug_names}).to_csv(OUT/'drugs.csv',index=False)
    pd.DataFrame({'disease':st.ids,'name':st.disease_names}).to_csv(OUT/'diseases.csv',index=False)
    (OUT/'splits.json').write_text(json.dumps(splitlog,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
