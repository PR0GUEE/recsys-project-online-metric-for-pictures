"""Sensitivity to historical windows and identification of ADVERT."""
import hashlib
import json
import numpy as np
import experiment as e

def recent(h,x,start,f):
    for days in [1,3]:
        z=h[h.t>=start-e.DAY*(days+1)]
        for key,label in [('i','doc'),('qi','phrase'),('ui','repeat')]:
            e.addhist(f,z,x,key,label+str(days),(x.i==0).to_numpy())
    # Treat ADVERT as VIDEO in the model inputs to remove its dedicated flag.
    f['video_or_ad']=f['VIDEO']+f['ADVERT']

if __name__=='__main__':
    data,_=e.read()
    mat={}
    for name in e.SPLIT:
        h,x=e.block(data,name)
        mat[name]=e.load_features(name,['search','meta','feed'])
        recent(h,x,e.SPLIT[name][0],mat[name])
    y=e.block(data,'train')[1].y.to_numpy()
    F=mat['test']
    slices=e.slices(x,F)
    sid=x.s.to_numpy()
    group=np.flatnonzero(np.r_[True,sid[1:]!=sid[:-1]])
    for horizon in ('1','3'):
        mask=np.logical_or.reduceat(F['repeat'+horizon+'_n']>0,group)
        slices['recent'+horizon]=mask
        slices['older'+horizon]=slices['repeat']&~mask
    base=e.C+e.P
    days1=e.cols('doc1','phrase1','repeat1')
    days3=e.cols('doc3','phrase3','repeat3')
    configs=[
        ('all_history',base),
        ('pooled_ads',[s for s in base if s not in ['VIDEO','ADVERT']]+['video_or_ad']),
        ('one_day',e.B+days1),
        ('three_days',e.B+days3),
        ('several_windows',base+days1+days3),
    ]
    scores={}
    for label,cols in configs:
        e.log('fit',label)
        z=e.fit(mat['train'],F,cols,y)
        scores[label]=e.evaluate(sid,x.y.to_numpy(),z,F['ADVERT'])
        if label=='all_history':
            for key,sign in [('push',1),('hide',-1)]:
                scores[key]=e.evaluate(sid,x.y.to_numpy(),z+sign*(F['repeat_n']>0),F['ADVERT'])
    pairs=[(k,'all_history') for k in scores]+[('all_history','pooled_ads')]
    dest=e.OUT/'recency.csv'
    e.summarize(slices,scores,pairs).to_csv(dest,index=False,float_format='%.9f')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest,e.OUT/'recency.py')}
    (e.OUT/'recency.json').write_text(json.dumps(manifest,indent=2)+'\n')
    e.log('done')
