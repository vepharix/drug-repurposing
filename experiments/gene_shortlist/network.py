"""Train a name-embedding and typed two-hop graph residual with leave-self-out priors."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from src.data import DATA
from .design import BUDGETS, OUT, Study

SEEDS=(17,29)
class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.d=nn.Linear(width,32)
        self.c=nn.Linear(width,32)
        self.drug_bias=nn.Linear(32,1)
        self.graph=nn.Sequential(nn.Linear(3,12),nn.GELU(),nn.Linear(12,1))
        self.drop=nn.Dropout(.12)

    def forward(self,d,c,g):
        de=self.drop(torch.tanh(self.d(d)))
        ce=self.drop(torch.tanh(self.c(c)))
        return de@ce.T/4+self.drug_bias(ce).T+self.graph(g).squeeze(-1)

def fingerprint():
    sha=hashlib.sha256()
    for f in ['network.py','design.py','PROTOCOL.md']:
        sha.update(Path(__file__).with_name(f).read_bytes())
    sha.update((DATA / 'splits/shortlist.json').read_bytes())
    return sha.hexdigest()

def fit(study,split,tr,va,te,prior,seed):
    folder=OUT/'network'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'{split}_{seed}.npz'
    signature=fingerprint()
    if path.exists():
        with np.load(path) as z:
            assert str(z['signature'])==signature
        return
    torch.manual_seed(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    # Fixed scaling fitted without held-out disease names.
    def standard(v,fit):
        return np.clip((v-fit.mean(0))/np.maximum(fit.std(0),.01),-6,6)
    dt=T(standard(study.dt,study.dt[tr]))
    ct=T(standard(study.ct,study.ct))
    ids=np.r_[va,te]
    y=T(study.y[tr]);y=y/y.sum(1,keepdim=True)
    model=Residual(dt.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    snapshots={}
    # Cover all five evidence budgets using four nested query draws.
    for epoch in range(1,65):
        b=BUDGETS[(epoch-1)%5]
        key=b,((epoch-1)//5)%4 if b else 0
        g=T(study.scaled[key][tr])
        offset=T(5*(prior[key][tr]+.3*study.scaled[key][tr,:,0]))
        model.train();opt.zero_grad(set_to_none=True)
        s=offset+model(dt[tr],ct,g)
        loss=-(y*torch.log_softmax(s,dim=1)).sum(1).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if epoch in (48,56,64):
            model.eval()
            with torch.no_grad():
                for (b,draw),features in study.scaled.items():
                    x=model(dt[ids],ct,T(features[ids])).cpu().numpy()
                    label=f'b{b}_d{draw}'
                    if label not in snapshots:snapshots[label]=[]
                    snapshots[label].append(x)
    arrays={}
    for key,values in snapshots.items():
        for rule,x in [('fixed',values[-1]),('late',np.mean(values,axis=0))]:
            x=x-x.min(1,keepdims=True)
            arrays[key+'_'+rule]=(x/np.maximum(x.max(1,keepdims=True),1e-9)).astype('float32')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,signature=signature,ids=ids,**arrays)
    tmp.replace(path)
    print(split,seed,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        st=Study()
        for split,tr,va,te in st.splits:
            prior=st.transfer(tr)
            for seed in SEEDS:fit(st,split,tr,va,te,prior,seed)
