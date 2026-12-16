"""Descriptive gaze audit. The sign of distance is positive for results above the click."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).parent
rng=np.random.default_rng(216)
pairs=[]
totals=[]
bypos=[]
matched=[]

def get(key):
    x=pd.read_parquet(key+'.parquet')
    x=x[x.to_click.notna()&(x.nfix>0)].copy()
    x['read']=(x.dwell>=200).astype(float)
    x['read100']=(x.dwell>=100).astype(float)
    x['read500']=(x.dwell>=500).astype(float)
    x['prior']=(x.early>=200).astype(float)
    x['strict']=(x.full>=200).astype(float)
    x['first']=(x.fix_order==0).astype(float)
    x['touched']=x.groupby('trial_id').look.transform('max')
    x['winner_pos']=x.pos+x.to_click
    return x
def summary(key,x):
    above=x[x.to_click>0]
    below=x[x.to_click<0]
    c=x[x.click==1]
    d=dict(layout=key,n=len(c),people=x.uid.nunique(),above=len(above),below=len(below),
           n_above_tasks=above.trial_id.nunique(),winner_fix=c.look.mean(),winner_first=c.winner_first.mean(),
           any_below=below.groupby('trial_id').look.max().sum()/len(c),any_card=c.touched.mean())
    for name in ['look','read','read500','prior']:
        t=above.groupby('trial_id')[name].mean()
        d.update({name+'_above':above[name].mean(),name+'_below':below[name].mean(),
                  name+'_all':(t==1).mean(),name+'_none':(t==0).mean()})
    totals.append(d)
    m=x.groupby('pos').agg(n=('pos','size'),gaze=('look','mean'),read=('read','mean'),chosen=('click','mean'),first=('first','mean'))
    m['layout']=key
    bypos.append(m.reset_index())
    if key=='gap':
        b=x.assign(side=np.sign(x.to_click)).groupby(['pos','side']).agg(n=('pos','size'),look=('look','mean'),read=('read','mean'),prior=('prior','mean'))
        b.to_csv(OUT/'look_by_side.csv')
        x.groupby(['pos','etype']).agg(n=('pos','size'),gaze=('look','mean'),read=('read','mean'),chosen=('click','mean')).to_csv(OUT/'by_type.csv')
        above.groupby('winner_pos').agg(n=('pos','size'),look=('look','mean'),read=('read','mean'),trials=('trial_id','nunique')).to_csv(OUT/'above.csv')
def contrast(a,b,cols,meta):
    u=a.uid.to_numpy()
    codes,people=pd.factorize(u)
    counts=np.bincount(codes)
    m=len(people)
    w=rng.multinomial(m,np.ones(m)/m,5000)
    diff=a[cols].values.astype(float)-b[cols].values.astype(float)
    sums=np.zeros((m,len(cols)))
    np.add.at(sums,codes,diff)
    lo,hi=np.quantile((w@sums)/(w@counts)[:,None],[.025,.975],axis=0)
    for j,k in enumerate(cols):
        pairs.append(dict(**meta,outcome=k,trials=len(a),people=m,above=a[k].mean(),below=b[k].mean(),
            delta=diff[:,j].mean(),lo=lo[j],hi=hi[j],above_only=(diff[:,j]==1).sum(),below_only=(diff[:,j]==-1).sum()))
def compare(key,x):
    for d in [1,2,3,4,5]:
        a=x[x.to_click==d].set_index('trial_id')
        b=x[x.to_click==-d].set_index('trial_id')
        common=a.index.intersection(b.index)
        a,b=a.loc[common],b.loc[common]
        masks={'all':a.pos>0,'one_click':a.nclick==1,'same_type':a.etype==b.etype,
               'both_organic':(a.etype=='organic')&(b.etype=='organic'),
               'first_screen':(a.visible0==1)&(b.visible0==1)}
        for scope,m in masks.items():
            if m.sum()<25: continue
            contrast(a[m],b[m],['look','read100','read','read500','prior','strict'],dict(layout=key,d=d,scope=scope))
    for d in [1,2,3]:
        t=x[x.to_click.abs()==d].copy()
        t['above']=t.to_click>0
        for keys in [['pos'],['pos','etype'],['pos','etype','uid']]:
            s=t.groupby(keys+['above'])[['look','read','prior']].mean().unstack()
            n=t.groupby(keys+['above']).size().unstack().fillna(0)
            w=n.min(axis=1)
            use=w>0
            for y in ['look','read','prior']:
                high,low=(np.average(s[y].loc[use,side],weights=w[use]) for side in [True,False])
                matched.append(dict(layout=key,d=d,keys='+'.join(keys),outcome=y,strata=use.sum(),
                    overlap=w.sum(),above=high,below=low,delta=high-low))
def main():
    for key in ['gap','tight','hybrid']:
        x=get(key)
        summary(key,x)
        compare(key,x)
    pd.DataFrame(totals).to_csv(OUT/'overview.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'pairs.csv',index=False)
    pd.concat(bypos).to_csv(OUT/'rank.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'same_rank.csv',index=False)
    print(pd.DataFrame(totals).T.round(4))
    a=pd.DataFrame(pairs)
    print(a.query('layout=="gap" and d==1 and outcome in ("look","read","prior")').round(4).to_string(index=False))
    print(pd.DataFrame(matched).head(9).round(4).to_string(index=False))
if __name__=='__main__': main()
