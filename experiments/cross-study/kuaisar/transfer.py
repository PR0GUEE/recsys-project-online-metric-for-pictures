"""Cross-query evidence contributed by users other than the recipient."""
import hashlib
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import experiment as e

# For q,i,u intersect users engaged with q and users engaged with i
# through another query, excluding u from every set.
def bridge(h,x):
    qobs=defaultdict(set)
    qclick=defaultdict(set)
    for q,u,y in h[['q','u','y']].itertuples(index=False,name=None):
        qobs[q].add(u)
        if y: qclick[q].add(u)
    pairs=x.i.isin(h.i)&(x.i>0)
    bydoc=defaultdict(set)
    for i,q,u,y in h.loc[h.i.isin(x.i[pairs]),['i','q','u','y']].itertuples(index=False,name=None):
        bydoc[i].add((u,q,y))
    cache={}
    out=np.zeros((8,len(x)),dtype='f')
    for j,(u,q,i) in enumerate(x[['u','q','i']].itertuples(index=False,name=None)):
        a,b=qobs.get(q,()),qclick.get(q,())
        out[0,j]=len(a)-(u in a)
        out[1,j]=len(b)-(u in b)
        if i not in bydoc:
            continue
        if (q,i) not in cache:
            seen,click=set(),set()
            for v,other,y in bydoc[i]:
                if other==q: continue
                seen.add(v)
                if y: click.add(v)
            cache[q,i]=(seen,click,len(seen.intersection(a)),len(click.intersection(b)))
        seen,click,ns,nc=cache[q,i]
        out[2,j]=len(seen)-(u in seen)
        out[3,j]=len(click)-(u in click)
        out[4,j]=ns-(u in a and u in seen)
        out[5,j]=nc-(u in b and u in click)
    out[6]=out[4]/np.sqrt(np.maximum(out[0]*out[2],1))
    out[7]=out[5]/np.sqrt(np.maximum(out[1]*out[3],1))
    return dict(zip(['q_users','q_clickers','d_users','d_clickers','shared_seen',
                     'shared_clicked','cosine_seen','cosine_clicked'],out))

def check():
    h=pd.DataFrame(dict(q=[1,2,1,1,3,1,4],u=[1,1,2,3,3,4,4],i=[1,2,2,3,2,3,2],y=[1,1,1,1,1,1,0]))
    x=pd.DataFrame(dict(q=[1,1,8],u=[1,4,1],i=[2,2,2]))
    z=bridge(h,x)
    np.testing.assert_array_equal(z['shared_seen'],[2,2,0])
    np.testing.assert_array_equal(z['shared_clicked'],[1,2,0])
    np.testing.assert_array_equal(z['d_users'],[2,2,3])

if __name__=='__main__':
    check()
    d,t=e.read()
    mat={}
    for name in e.SPLIT:
        h,x=e.block(d,name)
        e.log('building',name)
        mat[name]=e.load_features(name,['search','meta','feed'])
        mat[name].update(bridge(h,x))
    F=mat['test']
    slices=e.slices(x,F)
    sid=x.s.to_numpy()
    idx=np.flatnonzero(np.r_[True,sid[1:]!=sid[:-1]])
    for key in ['shared_seen','shared_clicked']:
        slices[key]=np.logical_or.reduceat(F[key]>0,idx)
        slices[key+'_no_repeat']=slices[key]&slices['no_repeat']
    y=e.block(d,'train')[1].y.to_numpy()
    B=e.C+e.P+e.U+['q_users','q_clickers','d_users','d_clickers']
    V=['shared_seen','cosine_seen']
    K=['shared_clicked','cosine_clicked']
    experiments=[
        ('controlled',B),
        ('shared_views',B+V),
        ('shared_clicks',B+V+K),
        ('clicks_only',B+K),
    ]
    scores={}
    for label,cols in experiments:
        e.log('fit',label)
        z=e.fit(mat['train'],F,cols,y)
        scores[label]=e.evaluate(sid,x.y.to_numpy(),z,F['ADVERT'])
    comparisons=[('controlled','controlled'),('shared_views','controlled'),
                 ('shared_clicks','shared_views'),('shared_clicks','controlled'),('clicks_only','controlled')]
    dest=e.OUT/'transfer.csv'
    e.summarize(slices,scores,comparisons).to_csv(dest,index=False,float_format='%.9f')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest,e.OUT/'transfer.py')}
    (e.OUT/'transfer.json').write_text(json.dumps(manifest,indent=2)+'\n')
    e.log('done')
