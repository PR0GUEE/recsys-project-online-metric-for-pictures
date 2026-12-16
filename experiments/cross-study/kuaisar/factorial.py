"""Exploratory Qilin transfer. Fit all combinations of three explicit flags."""
from itertools import product
import json
import hashlib
import numpy as np
import experiment as e

def indicators(f):
    f['video_or_ad']=f['VIDEO']+f['ADVERT']
    f['seen_without_click']=((f['repeat_n']>0)&(f['repeat_c']==0)).astype('f')
    f['clicked_before']=(f['repeat_c']>0).astype('f')

if __name__=='__main__':
    data,_=e.read()
    mat={}
    for name in e.SPLIT:
        mat[name]=e.load_features(name,['search','meta','feed'])
        indicators(mat[name])
    y=e.block(data,'train')[1].y.to_numpy()
    x=e.block(data,'test')[1]
    F=mat['test']
    slices=e.slices(x,F)
    sid=x.s.to_numpy()
    slices['ads_and_repeat']=slices['ads']&slices['repeat']
    base=[s for s in e.C if s not in ['VIDEO','ADVERT']]+['video_or_ad']
    options=[('ad','ADVERT'),('seen','seen_without_click'),('click','clicked_before')]
    scores={}
    for combo in product([False,True],repeat=3):
        flags=[(k,v) for (k,v),use in zip(options,combo) if use]
        label='_'.join(k for k,v in flags) or 'base'
        e.log('fit',label)
        pred=e.fit(mat['train'],F,base+[v for k,v in flags],y)
        scores[label]=e.evaluate(sid,x.y.to_numpy(),pred,F['ADVERT'])
    pairs=[(k,'base') for k in scores]
    for k in scores:
        parts=k.split('_')
        if len(parts)>1:
            pairs.extend((k,'_'.join(v for v in parts if v!=drop)) for drop in parts)
    pairs.append(('ad_seen_click','ad'))
    dest=e.OUT/'factorial.csv'
    e.summarize(slices,scores,pairs).to_csv(dest,index=False,float_format='%.9f')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest,e.OUT/'factorial.py')}
    (e.OUT/'factorial.json').write_text(json.dumps(manifest,indent=2)+'\n')
    e.log('done')
