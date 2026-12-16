"""Inputs are the frozen Qilin feature cache, in its original row order."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).parent
NAMES=['click','long_view','like']
def frames():
    return [pd.read_parquet(name+'.parquet') for name in ['train','val']]
def split(df):
    start=np.flatnonzero(np.r_[True,np.diff(df.request_key)!=0])
    sizes=np.diff(np.r_[start,len(df)])
    return start,sizes,np.repeat(np.arange(len(start)),sizes)
class Evaluation:
    def __init__(self,x):
        self.st,self.sizes,self.g=split(x)
        self.y=np.c_[x.click,x.click.astype(bool)&(x.page_time>=10),x.like].astype(float)
        self.idx=np.arange(len(x))-self.st[self.g]
        self.d=(self.idx<10)/np.log2(self.idx+2)
        n=np.add.reduceat(self.y,self.st,axis=0).astype(int).clip(0,10)
        self.ideal=np.r_[0,np.cumsum(1/np.log2(np.arange(2,12)))][n]
        self.ideal[self.ideal==0]=1
        self.users=pd.factorize(x.user_id.values[self.st])[0]
        self.base=self.score(-self.idx)
    def score(self,s):
        order=np.lexsort((-s,self.g))
        ndcg=np.add.reduceat(self.y[order]*self.d[:,None],self.st,axis=0)/self.ideal
        hits=[np.maximum.reduceat(self.y[order,2]*(self.idx<k),self.st) for k in (1,3,5)]
        return np.column_stack((ndcg,*hits))
    def report(self,models,refs,file):
        keys=list(models)
        arr=np.stack(list(models.values()),axis=1)
        n=np.bincount(self.users)
        sums=np.zeros((len(n),len(keys)*3))
        np.add.at(sums,self.users,arr[:,:,:3].reshape(len(self.st),-1))
        rng=np.random.default_rng(216)
        boot=[]
        for _ in range(25):
            w=rng.multinomial(len(n),np.full(len(n),1./len(n)),200)
            boot.append((w@sums)/(w@n)[:,None])
        boot=np.vstack(boot).reshape(-1,len(keys),3)
        rows=[]
        for r in refs:
            i=keys.index(r)
            lo,hi=np.quantile(boot-boot[:,i:i+1,:],[.025,.975],axis=0)
            for k,name in enumerate(keys):
                for m,metric in enumerate(NAMES):
                    diff=arr[:,k,m]-arr[:,i,m]
                    rows.append(dict(model=name,control=r,metric=metric,score=arr[:,k,m].mean(),
                        delta=diff.mean(),lo=lo[k,m],hi=hi[k,m],better=int((diff>1e-10).sum()),worse=int((diff< -1e-10).sum())))
        pd.DataFrame(rows).to_csv(OUT/(file+'_contrasts.csv'),index=False)
        table=pd.DataFrame(arr.mean(axis=0),index=keys,columns=NAMES+['hit1','hit3','hit5'])
        table.index.name='model'
        table.to_csv(OUT/(file+'.csv'))
        print(table.round(7).to_string(),flush=True)
def load_features():
    s=np.load('history/state.npz')
    return [(np.load('funnel/'+tag+'_static.npy')[:,1]!=0,s[key]) for tag,key in [('xt','train'),('xv','val')]]
