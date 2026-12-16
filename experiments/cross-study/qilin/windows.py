"""Rolling, expanding training history. Rerank only exceptions using ratios computed from completed train sessions."""
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from common import OUT,frames,split,Evaluation,load_features

def history(a,b):
    keys=['user_id','note_id']
    past=a[keys+['end','query']].copy()
    past['clicked']=a.click
    past['active']=a[['like','click','collect','comment','share']].any(axis=1).astype(int)
    last=a.position.where(a.click==1).groupby(a.request_key).transform('max')
    past['above']=((a.position<last)&(past.active==0)).astype(int)
    past['n']=1
    cols=['active','above','n','clicked']
    stats=past.groupby(keys+['end'],as_index=False)[cols].sum()
    stats[cols]=stats.groupby(keys)[cols].cumsum()
    first=past.groupby(keys+['query'],as_index=False).end.min().rename(columns={'end':'first_same'})
    def fill(rows):
        req=rows[keys+['query','start']].copy()
        req['i']=np.arange(len(rows))
        prev=pd.merge_asof(req.sort_values('start'),stats.sort_values('end'),by=keys,left_on='start',
                           right_on='end',allow_exact_matches=False)
        prev=prev.merge(first,how='left',on=keys+['query']).sort_values('i')
        fresh=(prev.start-prev.end<=3600).to_numpy()
        same=(prev.first_same<prev.start).to_numpy()
        return np.c_[prev[cols].fillna(0).to_numpy(int),fresh,same]
    return fill(a),fill(b)
def groups(x,h):
    active,above,count,clicked,recent,same=h.T
    flag=x.flag.values
    pos=x.position.values
    seen=count>0
    silent=seen & (active==0)
    # 0 new unmarked, 1 marked, 2 both, 3-4 earlier silence or reaction
    joint=np.select([seen&flag,flag,active>0,seen],[2,1,4,3],default=0)
    return dict(flag=flag.astype(int),repeat=np.select([active>0,seen],[4,3],default=0),joint=joint,
        flag_prior_click=np.where(flag,1,np.where(clicked>0,4,0)),
        flag_prior_unclicked=np.where(flag,1,np.where((clicked==0)&seen,3,0)),
        flag_click_both=np.where(flag,1,np.where(clicked>0,4,np.where(seen,3,0))),
        skip_split=np.where((joint==3)&(above>0),5,joint),
        skip_only=np.where((joint==3)&(above==0),0,joint),
        ignore_active=np.where(joint==4,0,joint),
        seen_count=joint+((joint>=3)&(count>=2))*2,
        hour=joint+((joint>=3)&(recent>0))*2,
        same_query=joint+((joint>=3)&(same>0))*2,
        slot=np.where(joint==1,5+np.digitize(pos,[2,3,4,6,11]),joint),
        keep_first=np.where(pos==1,0,joint),
        no_history_top=np.where((joint>=3)&(pos<=3),0,joint),
        only23=np.where((pos==2)|(pos==3),flag,False).astype(int))
def scores(a,b,ha,hb,label):
    train,test=groups(a,ha),groups(b,hb)
    use=train['joint']==0
    rank=a.position.values-1
    n=np.bincount(rank[use],minlength=30)
    total=np.bincount(rank[use],weights=a.click.values[use],minlength=30)
    curve=isotonic_regression(total/n,weights=n,increasing=False).x
    y=a.click.values
    models={}
    pars=[]
    for name,g in train.items():
        obs=np.bincount(g,weights=y,minlength=11)
        expected=np.bincount(g,weights=curve[rank],minlength=11)
        factor=np.divide(obs,expected,out=np.ones_like(obs),where=expected>0)
        factor[0]=1.
        # History-only and flag-only: use original separate factors, no overlap in training.
        if name in ['flag','repeat']:
            for z in np.unique(g[g>0]):
                select=train['joint']==z
                factor[z]=y[select].sum()/curve[rank[select]].sum()
        if name.startswith('flag_'):
            sz=train['joint']==1
            factor[1]=y[sz].sum()/curve[rank[sz]].sum()
        for z in np.unique(g[g>0]):
            pars.append(dict(window=label,model=name,code=z,factor=factor[z]))
        models[name]=curve[b.position.values-1]*factor[test[name]]
    return models,pars
def main():
    raw,v=frames()
    (raw['flag'],sa),(v['flag'],sb)=load_features()
    for x in raw,v:
        g=x.groupby(['user_id','session_id'])
        x['start']=g.request_start.transform('min')
        x['end']=g.request_end.transform('max')
    times=raw.drop_duplicates(['user_id','session_id']).start.quantile([.30,.475,.65,.825,1]).values
    times[-1]=raw.end.max()+1
    stats=[]
    params=[]
    total=[]
    users=[]
    for k in range(5):
        if k<4:
            a=raw[raw.end<times[k]].reset_index(drop=True)
            b=raw[(raw.start>=times[k])&(raw.end<times[k+1])].reset_index(drop=True)
        else:
            a,b=raw,v
        ha,hb=history(a,b)
        e=Evaluation(b)
        preds,p=scores(a,b,ha,hb,k)
        params.extend(p)
        out=dict(qilin=e.base,**{name:e.score(s) for name,s in preds.items()})
        print(k,a.request_key.nunique(),len(e.st),a.end.max(),b.start.min(),flush=True)
        if k==4:
            print('max score error',np.abs(preds['joint']-np.load('history/sparse.npz')['click_both']).max(),flush=True)
            e.report(out,['qilin','joint','flag'],'refinements')
        else:
            users.extend(b.user_id.values[e.st])
            total.append(out)
        for key,result in out.items():
            diff=result-e.base
            stats.append(dict(window=k,model=key,train=a.request_key.nunique(),test=len(e.st),
                    last_train=a.end.max(),first_eval=b.start.min(),last_eval=b.end.max(),likes=int(np.maximum.reduceat(e.y[:,2],e.st).sum()),likes_in_original_top10=int((e.base[:,2]>0).sum()),
                    gain_click=diff[:,0].mean(),gain_long=diff[:,1].mean(),gain_like=diff[:,2].mean(),
                    better=(diff[:,2]>1e-10).sum(),worse=(diff[:,2]< -1e-10).sum()))
    pd.DataFrame(params).to_csv(OUT/'factors.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'windows.csv',index=False)
    pooled={key:np.concatenate([z[key] for z in total]) for key in total[0]}
    e.st=np.arange(len(users))
    e.users=pd.factorize(np.array(users))[0]
    e.report(pooled,['qilin','joint','flag'],'earlier')
if __name__=='__main__':main()
