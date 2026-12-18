"""Disease-level paired summaries and poster figure for the prespecified comparisons."""
from src.data import RUNS
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=RUNS/'gene_identity'
REPORT=RUN/'figures'
METRICS=['ap','recall20']

def paired(values):
    x=np.asarray(values,dtype=float)
    assert len(x)>0 and np.isfinite(x).all()
    rng=np.random.default_rng(20261120)
    lo,hi=np.quantile(rng.choice(x,(5000,len(x))).mean(axis=1),[.025,.975])
    leave=(x.sum()-x)/(len(x)-1)
    return dict(n=len(x),delta=x.mean(),lo=lo,hi=hi,wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),
                ties=int((np.abs(x)<=1e-12).sum()),loo_min=leave.min(),loo_max=leave.max())

def contrasts(frame, scope, comparisons):
    rows=[]
    for (left,right) in comparisons:
        for metric in METRICS:
            table=frame.pivot(index='disease',columns='arm',values=metric)
            assert not table[[left,right]].isna().any().any()
            rows.append(dict(scope=scope,left=left,right=right,metric=metric,**paired(table[left]-table[right])))
    return rows

def transfer():
    raw=pd.read_csv(RUN/'transfer/per_disease.csv')
    rows=[]
    means=[]
    for cohort, frame in raw.groupby('cohort'):
        core=frame[frame.arm.isin(['real','rewire','popularity'])]
        assert core.disease.nunique()==(77 if cohort=='internal' else 13)
        per=core.groupby(['arm','disease'],as_index=False)[METRICS].mean()
        rows.extend(contrasts(per,cohort,[('real','rewire'),('real','popularity')]))
        means.append(per.groupby('arm',as_index=False)[METRICS].mean().assign(scope=cohort))
    ref=raw.query("partition=='reference' and arm in ['real','query25','query50']")
    per=ref.groupby(['arm','disease'],as_index=False)[METRICS].mean()
    rows.extend(contrasts(per,'thinning',[('real','query25'),('real','query50'),('query50','query25')]))
    means.append(per.groupby('arm',as_index=False)[METRICS].mean().assign(scope='thinning'))
    scope=raw.query("cohort=='internal' and arm in ['real','rewire','popularity']")
    partitions=scope.groupby(['partition','arm'],as_index=False)[METRICS].mean()
    partitions.to_csv(RUN/'transfer/partition_means.csv',index=False)
    dr=raw.query("arm in ['rewire','real']").groupby(['cohort','partition','arm','draw'],as_index=False)[METRICS].mean()
    dr.to_csv(RUN/'transfer/draw_means.csv',index=False)
    # Query thinning uses identical repeated disease sets; descriptive drug coverage is supplied separately.
    observed=raw.query("arm=='real'").copy()
    observed['seen_frac']=observed.seen/observed.positive
    observed['scoreable_frac']=observed.positive_score/observed.positive
    print('COVERAGE',observed.groupby('cohort')[['seen_frac','scoreable_frac','unseen_recall20']].mean().round(4).to_dict('index'))
    cf=pd.read_csv(RUN/'transfer/frequency_matched.csv')
    counts=[]
    for c,frame in cf.groupby('cohort'):
        x=frame.groupby('disease').win_prob.mean().dropna()
        counts.append(dict(cohort=c,win_probability=x.mean(),eligible_disease_repeats=int(frame.win_prob.notna().sum()),
                           eligible_positive_repeats=int(frame.eligible.sum()),**paired(x-.5)))
    pd.DataFrame(counts).to_csv(RUN/'transfer/matched_summary.csv',index=False)
    merged=pd.DataFrame(rows)
    merged.to_csv(RUN/'transfer/contrasts.csv',index=False)
    pd.concat(means).to_csv(RUN/'transfer/means.csv',index=False)
    print(merged.round(4).to_string(index=False))

def fusion():
    files=list((RUN/'fusion').glob('*_f*_s*.csv'))
    assert len(files)==30,len(files)
    raw=pd.concat([pd.read_csv(path) for path in files],ignore_index=True)
    assert not raw.duplicated(['epoch','seed','arm','disease']).any()
    assert (raw.groupby(['epoch','seed','arm']).disease.nunique()==77).all() and len(raw)==77*2*2*3
    rows=[]
    for (epoch,seed),part in raw.groupby(['epoch','seed']):
        for arm in ('rewire4100','rewire4101'):
            both=part[part.arm.isin(['real',arm])]
            rows.extend(dict(r,epoch=epoch,seed=seed) for r in contrasts(both,'fusion',[('real',arm)]))
    for epoch,part in raw.groupby('epoch'):
        part=part.copy()
        part.loc[part.arm!='real','arm']='rewire'
        per=part.groupby(['arm','disease'],as_index=False)[METRICS].mean()
        rows.extend(dict(r,epoch=epoch,seed='pooled') for r in contrasts(per,'fusion',[('real','rewire')]))
    raw.groupby(['epoch','seed','arm'],as_index=False)[METRICS].mean().to_csv(RUN/'fusion/means.csv',index=False)
    out=pd.DataFrame(rows)
    out.to_csv(RUN/'fusion/contrasts.csv',index=False)
    print(out.query("metric=='ap'").round(4).to_string(index=False))

def plot():
    means=pd.read_csv(RUN/'transfer/means.csv')
    partitions=pd.read_csv(RUN/'transfer/partition_means.csv')
    transfer_ci=pd.read_csv(RUN/'transfer/contrasts.csv')
    fusion_ci=pd.read_csv(RUN/'fusion/contrasts.csv')
    fig,grid=plt.subplots(2,2,figsize=(11.1,7.2),layout='constrained')
    axs=grid.ravel()
    blue='#176177'; gray='#60737d'; orange='#a75429'
    ax=axs[0]
    order=['popularity','rewire','real']
    for _,p in partitions.groupby('partition'):
        ax.plot(range(3),p.set_index('arm').loc[order,'ap'],'o-',color='#a4b7bd',lw=.9,ms=3)
    avg=means.query("scope=='internal'").set_index('arm').loc[order,'ap']
    ax.plot(range(3),avg,'o-',color=blue,lw=2.8)
    ax.set_xticks(range(3),['Drug\nfrequency','Rewired\ngenes','Observed\ngenes'])
    ax.set_ylabel('Mean average precision')
    ax.set_title('A   Internal retrieval across six disease splits',loc='left',fontweight='bold')
    ax.text(.04,.96,'Thin lines: split means',transform=ax.transAxes,va='top',fontsize=9)
    ax=axs[1]
    m=means.query("scope=='thinning'").set_index('arm').loc[['query25','query50','real']]
    ax.plot([25,50,100],m.ap,'o-',color=blue,lw=2)
    ax.set_xticks([25,50,100]);ax.set_xlabel('Query gene links retained (%)')
    ax.set_ylabel('Mean average precision')
    ax.set_title('B   Thinning the query disease profile',loc='left',fontweight='bold')
    for x,y in zip([25,50,100],m.ap):
        ax.annotate(f'{y:.3f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    for a in axs[:2]:
        a.set_ylim(0,.28);a.grid(axis='y',alpha=.22)
    ax=axs[2]
    specs=[('Internal transfer',transfer_ci.query("scope=='internal' and right=='rewire' and metric=='ap'").iloc[0]),
           ('DrugMechDB transfer',transfer_ci.query("scope=='external' and right=='rewire' and metric=='ap'").iloc[0]),
           ('Fusion, 32 epochs',fusion_ci.query("seed=='pooled' and epoch==32 and metric=='ap'").iloc[0]),
           ('Fusion, 64 epochs',fusion_ci.query("seed=='pooled' and epoch==64 and metric=='ap'").iloc[0])]
    for j,(_,r) in enumerate(specs):
        col=blue if j<2 else orange
        ax.plot([r.lo,r.hi],[j,j],color=col,lw=2)
        ax.scatter(r.delta,j,color=col,s=32,zorder=3)
    ax.axvline(0,color=gray,lw=1,ls='--')
    ax.set_yticks(range(len(specs)),[x[0] for x in specs]);ax.invert_yaxis()
    ax.set_xlabel('AP difference (observed − rewired)')
    ax.set_title('C   Effect of gene identity',loc='left',fontweight='bold')
    ax=axs[3]
    raw=pd.read_csv(RUN/'transfer/per_disease.csv')
    ext=raw.query("cohort=='external' and arm=='real'").sort_values(['positive','seen'])
    ix=np.arange(len(ext))
    ax.bar(ix,ext.positive,color='#c4d1d4',label='All annotated drugs')
    ax.bar(ix,ext.seen,color=blue,label='Used for a donor disease')
    ax.set_xticks(ix,range(1,1+len(ext)))
    ax.set_xlabel('DrugMechDB diseases ordered by annotation count')
    ax.set_ylabel('Annotated drugs per disease')
    ax.set_title('D   Coverage of the donor treatment lists',loc='left',fontweight='bold')
    ax.legend(frameon=False,loc='upper left',fontsize=9)
    for a in axs:
        a.spines[['top','right']].set_visible(False)
    REPORT.mkdir(parents=True, exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(REPORT/f'gene_identity_evidence.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    if sys.argv[1]=='transfer':
        transfer()
    elif sys.argv[1]=='fusion':
        fusion()
        plot()
    else:
        raise ValueError('Expected transfer or fusion')
