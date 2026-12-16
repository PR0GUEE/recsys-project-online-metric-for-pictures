"""AdSERP to Qilin. Use a fixation probability only to weight pairs in training."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from common import OUT,frames,split,Evaluation,load_features

def weight_sets(train,pairs,grp):
    raw=pd.read_csv(OUT.parent/'adserp/pairs.csv')
    near=raw[(raw.layout=='gap')&(raw.scope=='all')].set_index(['outcome','d'])
    i,j=pairs.T
    gap=train.position.values[i]-train.position.values[j]
    above=gap>0
    def gaze(label):
        p=near.loc[label].sort_index()
        a=p.above.to_numpy()[np.clip(abs(gap)-1,0,4)]
        b=p.below.to_numpy()[np.clip(abs(gap)-1,0,4)]
        return np.where(gap==0,(a+b)/2,np.where(above,a,b))
    def normalize(w,key):
        return w*np.bincount(key)[key]/np.bincount(key,weights=w)[key]
    r=gaze('read')
    h=train.position.values[j]
    shuffled=r.copy()
    order=np.lexsort((np.random.default_rng(213).random(len(j)),grp[i]))
    shuffled[np.argsort(grp[i],kind='stable')]=r[order]
    return dict(flat=np.ones(len(i)),above_x3=1+2*above,below_x3=1+2*(gap<0),
        local=1+2*((gap>0)&(gap<=2)),gaze_any=gaze('look'),gaze_200=r,
        gaze_500=gaze('read500'),gaze_no_last=gaze('prior'),
        gaze_shuffle=shuffled,gaze_by_query=normalize(r,grp[i]),gaze_by_position=normalize(r,h),
        above_by_position=normalize(1+2*above,h))
def features(tag,flag,state):
    return np.column_stack((np.load(tag+'.npy'),flag,state>0,state==3)).astype(np.float32)
def inputs():
    a,b=frames()
    ab,bb=load_features()
    x,z=features('xt',*ab),features('xv',*bb)
    st,n,group=split(a)
    pos=a.click.to_numpy()>0
    neg=~a[['click','like','collect','comment','share']].any(axis=1).to_numpy()
    idx=np.arange(len(a))
    raw=[]
    for i,k in zip(st,n):
        rows=idx[i:i+k]
        p,q=rows[pos[rows]],rows[neg[rows]]
        if len(p)*len(q):
            raw.append(np.c_[np.repeat(p,len(q)),np.tile(q,len(p))])
    pairs=np.vstack(raw)
    weights=weight_sets(a,pairs,group)
    return a,b,x,z,group,pairs,weights

def main():
    a,b,x,z,group,pairs,weights=inputs()
    e=Evaluation(b)
    scores=dict(qilin=e.base,frozen=e.score(np.load('history/sparse.npz')['click_both']))
    print('pairs, queries',len(pairs),np.unique(group[pairs[:,0]]).size,flush=True)
    stats=[]
    for key,w in weights.items():
        w=w/w.mean()
        stats.append(dict(model=key,pairs=len(w),min=w.min(),max=w.max(),std=w.std()))
        data=Pool(x,label=pos.astype(float),group_id=group,pairs=pairs,pairs_weight=w)
        for setting in ['layout','no_pos']:
            if setting=='no_pos':
                data=Pool(np.delete(x,15,axis=1),label=pos.astype(float),group_id=group,pairs=pairs,pairs_weight=w)
            model=CatBoostRanker(loss_function='PairLogit',iterations=80,depth=5,learning_rate=.09,
                 random_seed=211,l2_leaf_reg=4,bootstrap_type='No',random_strength=0,verbose=False,allow_writing_files=False)
            pred=model.fit(data).predict(z if setting=='layout' else np.delete(z,15,axis=1))
            s=e.score(pred)
            scores[setting+'_'+key]=s
            print(key,setting,s.mean(0)[:3],flush=True)
    pd.DataFrame(stats).to_csv(OUT/'weight_stats.csv',index=False)
    e.report(scores,['qilin','frozen','layout_flat','no_pos_flat'],'transfer')
if __name__=='__main__':main()
