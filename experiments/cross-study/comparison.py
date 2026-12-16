"""Join the paired estimates, preserving the original estimand of each experiment."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).parent
def read(name):return pd.read_csv(ROOT/name)
rows=[]
def add(dataset,target,n,flat,method,score,lo,hi):
    rows.append(dict(dataset=dataset,target=target,n=int(n),method=method,ndcg10=score,equal=flat,delta=score-flat,low95=lo,high95=hi))
a=read('adserp/models.csv').set_index('model')
q=read('qilin/symmetric_contrasts.csv')
y=read('yandex/symmetric.csv')
e=read('expedia/symmetric.csv')
for method,(ad,ql,ya,ex) in {
    'directional':('pair_direct','direct','read','read'),
    'arithmetic':('pair_sym_mean','mean','arithmetic','arithmetic'),
    'minimum':('pair_sym_min','min','min','minimum'),
    'harmonic':('pair_sym_harmonic','harmonic','harmonic','harmonic')}.items():
    row=a.loc[ad]
    add('AdSERP','final_click',row.n,a.loc['pair_flat','NDCG10'],method,row.NDCG10,row.lo_pair_flat,row.hi_pair_flat)
    for r in q[(q.model==ql)&(q.control=='flat')].itertuples():
        add('Qilin',r.metric,6811,r.score-r.delta,method,r.score,r.lo,r.hi)
    r=y[(y.split=='test')&(y.weights==ya)].iloc[0]
    add('Yandex','graded',r.positive,r.ndcg-r.delta_flat,method,r.ndcg,r.lo_flat,r.hi_flat)
    for r in e[(e.profile==ex)&(e.control=='flat')].itertuples():
        mode={'1':'random','0':'ordinary','all':'all'}[str(r.random_bool)]
        add('Expedia_'+mode,r.target,r.requests,r.control_ndcg10,method,r.ndcg10,r.lo95,r.hi95)
result=pd.DataFrame(rows).sort_values(['dataset','target','method'])
result.to_csv(ROOT/'comparison.csv',index=False,float_format='%.9f')
print(result[result.method=='arithmetic'].round(6).to_string(index=False))
