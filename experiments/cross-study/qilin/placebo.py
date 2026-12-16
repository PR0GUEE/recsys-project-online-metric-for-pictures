"""Preserve original scores, shuffle where exceptions occur. Never use validation labels for fitting."""
from common import OUT,frames,split,Evaluation,load_features
import numpy as np
import pandas as pd
import json,sys

def main(repo):
    _,b=frames()
    _,(flag,state)=load_features()
    e=Evaluation(b)
    params=json.loads((repo/'results/sparse_validation.json').read_text())['click']
    pos=b.position.values
    base=np.array(params['curve'])[pos-1]
    f=params['factors']
    def predict(m,h):
        penalty=np.select([m&(h>0),m,h==3,h>0],[f['both'],f['marked'],f['active'],f['silent']],default=1.)
        return base*penalty
    pred=predict(flag,state)
    saved=np.load('history/sparse.npz')['click_both']
    print('max score error',np.abs(saved-pred).max(),flush=True)
    scores=dict(qilin=e.base,frozen=e.score(pred),mark=e.score(predict(flag,state*0)),history=e.score(predict(flag&False,state)))
    bands={'1':pos==1,'2':pos==2,'3':pos==3,'4_5':(pos>=4)&(pos<=5),'6_10':(pos>=6)&(pos<=10),'11plus':pos>10}
    for group,mask in bands.items():
        scores['only_'+group]=e.score(predict(flag&mask,state*0))
        scores['remove_'+group]=e.score(predict(flag&~mask,state))
    for k in [1,2,3,5,10]:
        scores['freeze_top'+str(k)]=e.score(np.where(e.idx<k,10-e.idx,pred*.1))
    e.report(scores,['qilin','frozen','mark'],'location')
    mask_all={'all':pos>0,'mark':flag,'history':state>0}
    out=[]
    for kind,mask in mask_all.items():
        for group,g in bands.items():
            n=g&mask
            out.append(dict(kind=kind,slot=group,items=n.sum(),click=int(b.click.values[n].sum()),like=int(b.like.values[n].sum())))
    pd.DataFrame(out).to_csv(OUT/'slots.csv',index=False)
    rng=np.random.default_rng(413)
    report=[]
    for mode,key in [('mark',pos*4+state),('history',pos*2+flag),('joint',pos),('joint_size',pos*100+e.sizes[e.g])]:
        seq=np.argsort(key,kind='stable')
        start=np.flatnonzero(np.r_[True,np.diff(key[seq])!=0])
        idxs=[s for s in np.split(seq,start[1:]) if len(s)>1]
        control={'history':'mark','mark':'history'}.get(mode,'qilin')
        draws=[]
        for _ in range(250):
            ix=np.arange(len(key))
            for s in idxs:ix[s]=rng.permutation(s)
            new=predict(flag if mode=='history' else flag[ix],state if mode=='mark' else state[ix])
            draws.append(e.score(new)[:,:3].mean(0))
        d=np.array(draws)
        for j,k in enumerate(['click','long_view','like']):
            actual=scores['frozen'][:,j].mean()
            report.append(dict(shuffle=mode,metric=k,baseline=scores[control][:,j].mean(),
                 frozen=actual,mean=d[:,j].mean(),lo=np.quantile(d[:,j],.025),hi=np.quantile(d[:,j],.975),
                 draws=len(d),at_least_frozen=int((d[:,j]>=actual).sum())))
        print(mode,report[-1],flush=True)
    pd.DataFrame(report).to_csv(OUT/'placebo.csv',index=False)
if __name__=='__main__':
    from pathlib import Path
    main(Path(sys.argv[1]))
