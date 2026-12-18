"""Fixed-epoch paired retraining on original and degree-preserving DaG graphs."""
from src.data import RUNS
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.graph import rewire_bipartite
from experiments.evidence_study.study import Experiment
from src.evaluation import digest, per_disease_metrics, seed_all, write_json

DEST = RUNS / 'gene_identity/fusion'

def train(exp, graph, split, seed):
    seed_all(seed)
    model = exp.new_ranker('fusion')
    c, d, y = [torch.as_tensor(a, device=exp.device) for a in exp.data.training(split, exp.cfg)]
    te = exp.data.disease_indices(split['test'])
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    results = []
    for epoch in range(1,65):
        model.train()
        opt.zero_grad(set_to_none=True)
        enc = model.encode(graph,exp.names,exp.c_nodes,exp.d_nodes)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model.score(enc,c,d),y)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        if epoch in (32,64):
            m = per_disease_metrics(exp.data.labels[te],exp.rank(model,graph,te))
            results.extend(dict(epoch=epoch,disease=exp.data.diseases[ix],ap=m['ap'][i],recall20=m['recall_at_20'][i]) for i,ix in enumerate(te))
    return results

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    args=Namespace(output=DEST,device='cuda' if torch.cuda.is_available() else 'cpu',folds=list(range(5)),seeds=[17,29],epochs=64,width=48,
                   diagnostic_code=digest(Path(__file__)),protocol=digest(Path(__file__).with_name('PROTOCOL.md')))
    exp=Experiment(args)
    original=exp.kg.prepare(exp.kg.edges,exp.device)
    for arm in ('real','rewire4100','rewire4101'):
        graph=original
        if arm!='real':
            altered, audit=rewire_bipartite(exp.kg.edges['DaG'],int(arm[-4:]))
            graph=exp.kg.prepare(dict(exp.kg.edges,DaG=altered),exp.device,original)
            assert torch.equal(graph.features,original.features)
            write_json(DEST/(arm+'.json'),audit)
        for split in exp.splits:
            for seed in args.seeds:
                file=DEST/f"{arm}_f{split['fold']}_s{seed}.csv"
                if not file.exists():
                    rows=train(exp,graph,split,seed)
                    frame=pd.DataFrame(rows).assign(arm=arm,fold=split['fold'],seed=seed)
                    assert len(frame)==2*len(split['test'])
                    tmp=file.with_suffix('.tmp')
                    frame.to_csv(tmp,index=False)
                    tmp.replace(file)
                print(file.stem,flush=True)

if __name__=='__main__':
    main()
