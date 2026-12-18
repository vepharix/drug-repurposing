"""Build a standalone Chinese report with filterable fixed-realization drug-level evidence."""
from src.data import RUNS
from pathlib import Path
import base64
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
RUN=RUNS/'shortlist'
DEST=RUN/'report'
BUDGETS=[1,5,10,20,0]
M=['A','B','C','D','E']
def table(head,rows):
    def cell(tag,x):return f'<{tag}>{html.escape(str(x))}</{tag}>'
    return '<table><thead><tr>'+''.join(cell('th',x) for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',x) for x in row)+'</tr>' for row in rows)+'</tbody></table>'
def fig(means,pop):
    x=np.arange(5)
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.2),layout='constrained')
    ax=axes[0]
    for m,color,label in [('A','#206879','Gene transfer'),('C','#92a937','Target adjustment'),('D','#ad5131','Graph–text adjustment')]:
        ax.plot(x,[means.loc[b,m].hits for b in BUDGETS],'o-',color=color,label=label)
    ax.axhline(pop,ls='--',color='#657073',label='Drug frequency')
    ax.set_ylabel('Known drugs in top 20 per disease');ax.legend(frameon=False,fontsize=8)
    ax=axes[1];ds=means.xs('D',level='method').loc[BUDGETS]
    ax.bar(x-.16,ds.gained,width=.32,color='#23798b',label='Gained vs transfer')
    ax.bar(x+.16,-ds.lost,width=.32,color='#ad5131',label='Displaced vs transfer')
    ax.axhline(0,color='#444',lw=.7);ax.set_ylabel('Known drugs per disease');ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_xticks(x,['1','5','10','20','All']);ax.set_xlabel('Query disease genes available')
        ax.spines[['top','right']].set_visible(False)
    file=DEST/'figures'/'gene_shortlist_results.png'
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file,dpi=165);plt.close(fig)
    return base64.b64encode(file.read_bytes()).decode()
def interval(v):
    return np.quantile(np.random.default_rng(20261120).choice(v,(5000,len(v))).mean(axis=1),[.025,.975])
def generate():
    r=pd.read_csv(RUN/'results.csv.gz')
    r['cohort']=r.split.where(~r.split.str.startswith('ref'),'ref')
    rr=r[r.cohort=='ref']
    assert rr.disease.nunique()==77 and (rr.gain_unseen+rr.gain_seen_zero+rr.gain_positive==rr.gained).all()
    assert (r.gain_below+r.gain_boundary==r.gained).all() and not r.query("method in ['B','E']").gain_below.any()
    metrics=['hits','gained','lost','ap','recall20','expected_hits','gain_unseen','gain_seen_zero','gain_positive','gain_boundary','gain_below','hits_unseen']
    means=rr.groupby(['budget','method'])[metrics].mean()
    r.groupby(['cohort','budget','method'])[metrics].mean().to_csv(RUN/'matrix_summary.csv')
    labels=['1','5','10','20','全部']
    matrix=table(['公开基因','A 治疗迁移','B 靶点破并列','C 靶点调全榜','D 图文调全榜','E 图文破并列'],
        [[lbl,*[f'{means.loc[b,m].hits:.2f} ／ {means.loc[b,m].gained:.2f}' for m in M]] for b,lbl in zip(BUDGETS,labels)])
    freq=pd.read_csv(RUN/'frequency_control.csv').groupby(['budget','method']).hits.mean()
    pivot=rr.groupby(['budget','disease','method']).hits.mean().unstack()
    ci=[]
    for b in BUDGETS:
        for m1,m2 in [('D','A'),('D','C'),('D','E')]:
            x=(pivot[m1]-pivot[m2]).xs(b);lo,hi=interval(x)
            ci.append([b,m1,m2,x.mean(),lo,hi])
    pd.DataFrame(ci,columns=['budget','left','right','difference','low','high']).to_csv(RUN/'disease_paired_intervals.csv',index=False)
    stats=table(['基因','D 新增','D 挤出','D 净增／病','D−A 描述性区间','A → D 平均 AP','仅按频率 / C 加频率命中'],
        [[lbl,f'{means.loc[b,"D"].gained:.2f}',f'{means.loc[b,"D"].lost:.2f}',f'{v:.2f}',f'{lo:.2f} 至 {hi:.2f}',
          f'{means.loc[b,"A"].ap:.3f} → {means.loc[b,"D"].ap:.3f}',f'{freq[b,"frequency"]:.2f} / {freq[b,"P"]:.2f}']
         for (b,m,ref,v,lo,hi),lbl in zip([i for i in ci if i[2]=='A'],labels)])
    target=pd.read_csv(RUN/'target_control.csv');prot=pd.read_csv(RUN/'protected15_5.csv')
    families={'cancer':'癌症','nervous':'神经系统疾病','cardiovascular':'心血管疾病','immune':'免疫系统疾病','external':'外部 DrugMechDB'}
    fv=[]
    for split,name in families.items():
        grp=r[(r.split==split)&(r.budget==0)]
        v=grp.groupby('method')[['hits','hits_unseen']].mean()
        tg=target[(target.split==split)&(target.budget==0)]
        pg=prot[(prot.split==split)&(prot.budget==0)]
        fv.append([name,grp.disease.nunique(),*[f'{v.loc[m,"hits"]:.2f}' for m in ['A','C','D']],
                   f'{tg.hits.mean():.2f} / {tg.hits_unseen.mean():.2f}',f'{pg.hits.mean():.2f} / {pg.hits_unseen.mean():.2f}'])
    ft=table(['全基因测试','病种数','A 命中','C 命中','D 命中','单排靶点 命中 / 未见','15＋5 命中 / 未见'],fv)
    stab=pd.read_csv(RUN/'stability.csv.gz').query("method=='D'").groupby(['budget','factor']).common20.mean()
    sut=table(['公开基因','只换训练种子','只换公开基因','只减参考疾病'],[[l,f'{stab[b,"init"]:.2f}',f'{stab[b,"genes"]:.2f}' if b else '全部公开，无抽样',f'{stab[b,"donors"]:.2f}'] for b,l in zip(BUDGETS,labels)])
    chart=fig(means,freq[1,'frequency'])
    log=pd.read_csv(RUN/'drug_audit.csv.gz',keep_default_na=False);short=pd.read_csv(RUN/'top20.csv.gz')
    log=log[(log.draw==0)&(log.seed==17)].copy();short=short[(short.draw==0)&(short.seed==17)].copy()
    drugs=pd.read_csv(RUN/'drugs.csv').set_index('drug').name.to_dict()
    diseases=pd.read_csv(RUN/'diseases.csv').set_index('disease').name.to_dict()
    details={}
    for df in (log,short):df['cohort']=df.split.where(~df.split.str.startswith('ref'),'ref')
    keys=['cohort','disease','budget','method']
    grouped_top=short.groupby(keys)
    for key,dr in log.groupby(keys):
        ts=grouped_top.get_group(key).sort_values('rank')
        assert len(ts)==20 and ts.drug.is_unique
        a=dr[['drug','base_score','base_min','base_max','rank_min','rank_max','rank','reference_count','overlap',
              'change','target_rank_min','target_rank_max','primary','secondary','shared_genes']].round(4)
        details['|'.join(map(str,key))]=[ts[['drug','known']].values.tolist(),a.values.tolist()]
    case=log.query("cohort=='ref' and disease=='Disease::DOID:2531' and method=='D' and budget==0").copy()
    ctab=[]
    for name in ['Imatinib','Dasatinib','Nilotinib','Mitoxantrone','Vinorelbine','Prednisolone']:
        q=case[case.drug.map(drugs)==name].iloc[0]
        ctab.append([name,f'{q.base_score:.3f}',f'{q.base_min}–{q.base_max}' if q.base_min!=q.base_max else q.base_min,
                     q.overlap,f'{q.target_rank_min}–{q.target_rank_max}' if q.target_rank_min!=q.target_rank_max else q.target_rank_min,
                     q['rank'],{'gained':'新增','lost':'挤出','outside':'榜外','kept':'保留'}[q.change]])
    case_table=table(['药物','A 分数','A 名次或区间','重合基因','靶点单排','D 名次','变化'],ctab)
    pages=[]
    pages.append(f'''<h1>少量疾病基因能找回哪些治疗药物</h1>
<p class="sub">Hetionet 疾病冷启动检索及 DrugMechDB 跨资源复核　·　2026 年 11 月 20 日</p>
<p>每个疾病从 1,552 个候选药中选 20 个。我们追问两个不同的结果：前二十位一共命中多少种已知药物，以及调整排名后，有多少原来漏掉的药进榜、多少原来命中的药落榜。</p>
<p><b>基因很少时，图文调整主要救回参考疾病已经用过的药；若目标是覆盖参考清单外的药物，直接的靶点证据更值得单独考察。</b>只给 1 个基因时，图文调整把每病平均命中从 1.28 提到 2.05，但药物频率单排达到 2.45。给全基因时，基础迁移已达到 3.38，图文调整为 3.44，两者的净差不确定。跨资源队列呈现另一种情形：靶点单排找回 23 对，图文调整找回 4 对。</p>
<h2>基因预算与排序方法</h2><p>每格为<b>命中数 ／ 相对 A 新增数</b>，单位均为每个疾病前 20 名中的已知药物数。小数来自 77 个疾病及重复实验的平均。A 的新增数按定义为零。</p>{matrix}
<p>A 用相似疾病的用药清单打分。B 只用已知药物靶点区分 A 的同分药物。C 允许靶点修正整个榜单。D 在 C 上学习图文修正。E 仅用图文修正打破 A 的并列。</p><img class="figure" alt="基因预算与各方案的命中、D 的新增和挤出" src="data:image/png;base64,{chart}">''')
    pages.append(f'''<h2>新增命中从哪里来</h2>{stats}
<p>只有 1 个基因时，D 每个疾病新增 0.927 个命中。其中 0.679 个来自“参考疾病用过，但基础迁移分为零”的药，0.058 个来自参考清单外，其余 0.190 个原有正分。从原名次看，0.755 个来自第 20 名边界的并列组，0.172 个来自严格低于原门槛的药物。只破并列的 E 已达到 1.96 个命中，比 D 少 0.09 个。</p>
<p>加入训练药物频率作为事后对照后，1 基因条件下 C 加频率的命中为 2.38，超过 D 的 2.05。到 10 基因，D 为 3.03，同口径的频率修正为 2.72，两者差为 0.31 个／病，描述性区间 0.14 至 0.49。AP 和前二十位命中衡量不同目标；验证集选择了 AP 最好的修正强度，这可能与最大化固定名单的命中数不同。</p>
<h2>逐药核对　血液系统肿瘤</h2><p>下表固定常规测试折、全部基因、种子 17。选择该病是因为它包含此前提到的伊马替尼。其基础分为零，与许多药物并列；单按重合数排第 6，C 排第 30，D 排第 35。靶点单排第 6 的旧观察可以复现。</p>{case_table}
<p>该疾病的 D 名单保留 8 个、找回 3 个、挤出 5 个已知药物，总命中从 13 降至 11。达沙替尼和尼洛替尼分别有 16 和 15 个重合基因，均在参考清单之外。这个例子同时展示了有效补回和名单位置的代价。重合基因是数据库里的共同注释，不能单凭此确定临床机制。</p>''')
    pages.append(f'''<h2>整类疾病留出与外部复核</h2><p>以下均使用全部可用基因。每组内先按疾病计算再平均；“未见”指该药在该实验所有训练疾病的治疗清单中都未出现。不同家族可有交集，不能相加。</p>{ft}
<p>外部 13 个疾病有 98 条治疗记录，其中 88 条的药物在参考清单中未出现。基础排名在 13 份前二十名单中合计命中 2 对，图文调整的两个训练种子各命中 4 对，清单外均为 0。单按靶点重合数合计命中 23 对，其中 22 对为清单外药物。23 对集中在 4 个疾病，精神分裂症和内源性抑郁两病合计占 19 对；这一结果对队列构成敏感。</p>
<h3>观察外部结果后的两项探索性检查</h3><p>第一，打乱药物与基因的具体对应关系，同时保持两端的连接数。将并列名次按等概率处理，外部真实靶点的期望命中为 21.23 对，20 张重连图平均为 4.11 对，范围 1.45 至 5.50。清单外的期望命中分别为 19.43 和 3.83 对。度数无法单独解释这个队列中观察到的差异；DrugMechDB 按机制收录记录，不能排除来源相关和注释偏好。</p>
<p>第二，保留 A 的前 15 项，其余 5 席按靶点重合从尚未入选者中补充，没有正重合才回填 A。外部共命中 8 对，相比 A 新增 6、挤出 0，命中 5 个清单外药物–疾病对。内部为 251 对，相比 A 的 260 对新增 21、挤出 30，其中新增的 16 对来自清单外。固定位置能扩大覆盖，也会牺牲某些已有命中。该配额是看过结果后的检验，并非已验证的最优方案。</p>
<p>癌症家族的 29 个疾病整体留出时，A 和 D 的平均命中约为 0.34 和 0.33。靶点单排共命中 38 对，其中 36 对为清单外。该划分隔离的是本体家族，不能保证所有跨家族的分子相似性都消失。</p>''')
    pages.append(f'''<h2>同一药物名单有多稳定</h2><p>下表给出两份 D 名单共同保留的药物数，满分为 20。每次仅改变列中注明的因素。参考疾病扰动以每折固定抽取约四分之三供体替代完整清单，冻结神经模型与调整权重，因此只反映迁移环节的变化。</p>{sut}
<p>只有 1 个基因时，更换公开基因留下 9.60 个共同候选，只换模型种子则留下 12.56 个。公开 20 个基因时，两者升至 14.19 和 16.37。只换证据产生合理的排序变化，不宜并入训练随机性。训练仅有两个初始化，不能据此精确估计训练方差。</p>
<h2>实验怎样避免提前看到答案</h2><p>常规五折沿用既定疾病名单，测试疾病治疗记录只在评估时揭示。每个预算做四次独立基因排列，1、5、10、20 个基因取同一排列的嵌套前缀；全部基因条件只算一次。8 个内部疾病不足 20 个基因，按实际数量全用。训练疾病模拟查询时去掉它自己的治疗清单贡献，基因稀有度来自参考疾病。D 使用名称的冻结 BioLinkBERT 向量及公开的疾病–基因与药物–基因重合特征，是本轮新训练的修正器。这里没有沿用可看到完整疾病图的旧 GNN。</p>
<p>图文修正使用全候选列表损失训练 64 轮，比较固定 64 轮和 48、56、64 轮的平均预测。按独立验证疾病的平均 AP 选择修正权重（0、0.15、0.5、1.5）和轮次规则，两种子共用所选设置。外部使用全部 77 个内部疾病训练，只沿用内部验证设置的众数。家族由现有 Disease Ontology 的 is_a 及替代标识确定，非该家族疾病划出验证组。共完成 20 次神经训练。</p>
<p>具体清单按固定且与标签无关的顺序裁断同分；同时保存并列名次区间和期望命中数。疾病配对区间为对 77 个疾病重抽 5,000 次的描述性区间，划分、重复抽基因和两次初始化不当作独立病种。所有“命中”均指找回既有数据库记录，未标记候选中可能有尚未收录的有效药物。</p>''')
    selectors=''.join(f'<label>{name}<select id="{k}"></select></label>' for k,name in [('cohort','测试组'),('disease','疾病'),('budget','公开基因'),('method','方法')])
    audit=f'''<section id="review"><h2>逐药核对</h2><p>固定第 1 次基因抽样与训练种子 17。可切换疾病、基因数量和方法，查看完整 20 项以及该病全部已知药物的名次、分数与依据。分数只在本方法内比较；B 和 E 先按主分、再按次分排序。</p><div class="controls">{selectors}</div><p id="casecount"></p><details open><summary>该疾病的全部已知治疗记录</summary><div class="scroll"><table id="audit"></table></div></details><details><summary>展开完整前 20 候选名单</summary><table id="shortlist"></table></details></section>'''
    CSS="""*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#203236;font:16px/1.66 'Microsoft YaHei',sans-serif}main{max-width:1080px;margin:26px auto;background:white;padding:35px 48px}h1{font-size:32px;line-height:1.28;color:#143c45}h2{font-size:23px;color:#174f5c;margin:24px 0 10px}h3{font-size:18px}p{margin:10px 0 14px}.sub{color:#5d7076;font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #d6e1e0;padding:7px;text-align:left}th{background:#edf4f4;color:#214b55}.figure{width:100%;margin:12px 0}.controls{display:flex;flex-wrap:wrap;gap:12px}label{display:grid;font-size:13px;color:#40656b}select{padding:.5em;font:inherit;max-width:100%}.scroll{overflow-x:auto}summary{cursor:pointer;color:#155461;font-weight:bold;margin:12px 0}#audit{font-size:12px}#audit td:last-child{overflow-wrap:anywhere;min-width:110px}.jump{color:#175e6b}.paper{margin:26px 0}@media(max-width:700px){main{margin:0;padding:16px}.paper{overflow-x:auto}}@page{size:A4;margin:16mm}@media print{body,main{background:white;margin:0;padding:0;max-width:none;font-size:11pt;line-height:1.5}h1{font-size:22pt}h2{font-size:16pt;margin:0 0 8px}h3{font-size:12pt}p{margin:8px 0}table{font-size:9pt}th,td{padding:4px}.paper{break-after:page;margin:0}.paper:last-of-type{break-after:auto}#review,.jump{display:none}.figure{max-height:72mm;object-fit:contain}}"""
    payload=json.dumps(dict(names=diseases,drugs=drugs,rows=details),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    code=(HERE/'reader.js').read_text(encoding='utf8')
    report='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>少量疾病基因与药物短名单实验报告</title><style>'+CSS+'</style><main><a class="jump" href="#review">跳到逐药核对 ↓</a>'+''.join('<article class="paper">'+page+'</article>' for page in pages)+audit+'</main><script type="application/json" id="records">'+payload+'</script><script>'+code+'</script></html>'
    (DEST/'少量疾病基因与药物短名单_实验报告.html').write_text(report,encoding='utf8')
    print('Report cases:',len(details),'positive audit records:',len(log),'shortlists:',len(short)//20)
if __name__=='__main__':generate()
