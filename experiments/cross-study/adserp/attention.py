"""Cross-fitted pseudo-labels for *training* negatives. The click position is available only in the log."""
import numpy as np
import pandas as pd
from gaze import OUT,get
from models import reg
from scipy.stats import rankdata
def auc(y,p):
    n=y.sum()
    return (rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def main():
    x=get('gap').reset_index(drop=True)
    x['above']=(x.to_click>0).astype(float)
    x['dist']=abs(x.to_click).clip(upper=5)
    x['ad']=(x.etype=='native_ad').astype(float)
    x=x.join(pd.get_dummies(x.etype,prefix='type',dtype=float))
    cols=['pos','top_y','height','width']+[c for c in x if c.startswith('type_')]
    rng=np.random.default_rng(312)
    labels=[]
    for group in np.array_split(rng.permutation(x.uid.unique()),5):
        val=x.uid.isin(group)
        a,b=x[~val],x[val&(x.click==0)]
        a0=a[a.click==0]
        def rate(keys):
            nums=a0.groupby(keys).read.agg(['sum','size'])
            nums['p']=(nums['sum']+10*a0.read.mean())/(nums['size']+10)
            return b[keys].join(nums.p,on=keys).p.fillna(a0.read.mean()).values
        def model(keys):
            return reg(a0[keys].values,a0.read.values,b[keys].values).clip(0,1)
        table=b[['uid','trial_id','read','dist','above']].copy()
        table['hard_skip']=b.above
        table['constant']=a0.read.mean()
        table['side_rate']=rate(['above'])
        table['side_distance']=rate(['above','dist'])
        table['pos_rate']=rate(['pos'])
        table['pos_side']=rate(['pos','above'])
        table['layout']=model(cols)
        table['layout_gap']=model(cols+['to_click','above','dist'])
        table['pos_ctr']=b.pos.map(a.groupby('pos').click.mean()).fillna(0)
        table['choice_model']=reg(a[cols].values,a.click.values,b[cols].values).clip(0,1)
        labels.append(table)
    table=pd.concat(labels)
    rows=[]
    for name,use in {'all':table.dist>0,'adjacent':table.dist==1,'above':table.above==1,'below':table.above==0}.items():
        sub=table.loc[use]
        codes,people=pd.factorize(sub.uid)
        n=len(people)
        weight=rng.multinomial(n,np.full(n,1/n),5000)
        y=sub.read.to_numpy()
        count=np.bincount(codes)
        ref=(sub.layout.values-y)**2
        for model_name in table.columns[5:]:
            p=sub[model_name].values
            err=(p-y)**2
            diff=np.bincount(codes,weights=err-ref)
            lo,hi=np.quantile((weight@diff)/(weight@count),[.025,.975])
            rows.append(dict(scope=name,model=model_name,items=len(y),positive=y.mean(),auc=auc(y,p),
                brier=err.mean(),vs_layout=(err-ref).mean(),lo=lo,hi=hi))
    res=pd.DataFrame(rows)
    res.to_csv(OUT/'attention.csv',index=False)
    print(res[res.scope=='all'].round(4).to_string(index=False))
    both=x[x.etype.isin(['organic','native_ad'])]
    rows=[]
    for k in ['all','top5']:
        use=both if k=='all' else both[both.pos<=5]
        grouped=use.groupby(['pos','ad'])[['click','look','read']].mean().unstack()
        c=use.groupby(['pos','ad']).size().unstack().fillna(0)
        w=c.min(axis=1)
        ok=w>0
        for y in ['click','look','read']:
            p,q=[np.average(grouped[y].loc[ok,i],weights=w[ok]) for i in [1,0]]
            rows.append(dict(scope=k,outcome=y,mass=int(w.sum()),positions=int(ok.sum()),ad=p,organic=q,delta=p-q))
    pd.DataFrame(rows).to_csv(OUT/'ad_match.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
if __name__=='__main__':main()
