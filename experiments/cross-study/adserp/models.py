"""Cross-fit on new participants. Holdout predictions depend only on original layout."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostRanker, Pool

OUT=Path(__file__).parent
CFG=dict(iterations=80,depth=5,learning_rate=.09,l2_leaf_reg=4,allow_writing_files=False,
         random_seed=211,verbose=False,bootstrap_type='No',random_strength=0)
def reg(x,y,test,w=None):
    return CatBoostRegressor(**CFG).fit(x,y,sample_weight=w).predict(test)
def sample(x,y):
    idx,group=np.unique(x,return_inverse=True)
    mask=np.flatnonzero(y==1)
    mapping=np.empty(len(idx),int)
    mapping[group[mask]]=mask
    others=np.flatnonzero(y==0)
    return group,np.stack((mapping[group[others]],others),axis=1)
def fold(train,test,cols):
    x,z=train[cols].values,test[cols].values
    y=train.click.values.astype(float)
    above=train.to_click.values>0
    f=train.look.values
    read=train.dwell.values>=200
    fired=(f>0)|(y>0)
    g,pairs=sample(train.trial_id.values,y)
    out={}
    out['original']=-test.pos.values
    out['position_ctr']=test.pos.map(train.groupby('pos').click.mean()).fillna(0).values
    out['type_prior']=reg(train[cols[5:]].values,y,test[cols[5:]].values)
    out['click_layout']=reg(x,y,z)
    out['above_minus']=reg(x,y-.5*above,z)
    out['read_minus']=reg(x,y-.5*read*(1-y),z)
    out['above_weight']=reg(x,y,z,1+2*above)
    out['gaze_weight']=reg(x,y,z,1+2*f*(1-y))
    out['gaze_only']=reg(x,f,z)
    out['gaze_positive']=reg(x,y+.2*f,z)
    out['funnel']=reg(x,fired.astype(float),z)*reg(x[fired],y[fired],z)
    near=np.abs(train.to_click.values)<=2
    distributed={}
    for d in range(1,6):
        a=train.loc[train.to_click==d].set_index('trial_id')
        b=train.loc[train.to_click==-d].set_index('trial_id')
        joint=a.index.intersection(b.index)
        distributed[d]=[(v.loc[joint].dwell>=200).mean() for v in (a,b)]
    left,right=np.array(list(distributed.values()))[np.clip(np.abs(train.to_click.values).astype(int)-1,0,4)].T
    direct=np.where(above,left,right)
    for name,w in {'direct':direct,'sym_mean':(left+right)/2,'sym_min':np.minimum(left,right),
                   'sym_harmonic':2*left*right/(left+right),'inverse':np.where(above,right,left),'flat':np.ones_like(y),'above':1+above*2,'below':1+2*(~above),
                   'near':1+2*near,'above_near':1+2*(near & above),
                   'seen':1+2*f,'read':1+2*read,'seen_only':f,'seen_above':1+2*(above & (f>0))}.items():
        wp=w[pairs[:,1]].astype(float)
        m=wp>0
        data=Pool(x,label=y,group_id=g,pairs=pairs[m],pairs_weight=(wp[m]/wp[m].mean()))
        out['pair_'+name]=CatBoostRanker(loss_function="PairLogit",**CFG).fit(data).predict(z)
    return out

def main():
    df=pd.read_parquet('gap.parquet')
    df=df[df.to_click.notna() & (df.nfix>0)].sort_values(['trial_id','pos']).reset_index(drop=True)
    mat=pd.get_dummies(df.etype,prefix='type',dtype=float)
    df=df.join(mat)
    cols=['pos','top_y','height','width','left_x',*mat.columns]
    people=df.uid.unique()
    rng=np.random.default_rng(312)
    metrics=[]
    for k,group in enumerate(np.array_split(rng.permutation(people),5)):
        isin=df.uid.isin(group)
        a,b=df[~isin].copy(),df[isin].copy()
        scores=fold(a,b,cols)
        winners=b[b.click>0]
        per=winners[['trial_id','uid','pos']].copy()
        per['fold']=k
        for key,pred in scores.items():
            pos=pd.Series(pred,index=b.index).groupby(b.trial_id).rank(ascending=False,method='first')
            per[key]=pos.loc[winners.index]
        metrics.append(per)
        print(k,len(per),flush=True)
    d=pd.concat(metrics)
    names=list(scores)
    order=d[names].values
    values=(order<=10)/np.log2(1+order)
    counts=d.groupby('uid').size()
    clustered=pd.DataFrame(values,columns=names).groupby(d.uid.to_numpy()).sum().values
    random=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),5000)
    boot=(random@clustered)/(random@counts.values)[:,None]
    res=pd.DataFrame({'model':names,'n':len(d),'NDCG10':values.mean(0),**{'hit'+str(k):(order<=k).mean(0) for k in (1,3,5,10)}})
    for base in ['original','click_layout','pair_flat','pair_direct']:
        i=names.index(base)
        res['delta_'+base]=values.mean(0)-values.mean(0)[i]
        res['lo_'+base],res['hi_'+base]=np.quantile(boot-boot[:,[i]],[.025,.975],axis=0)
    res.to_csv(OUT/'models.csv',index=False)
    pd.DataFrame(values,columns=names).groupby(d.fold.to_numpy()).mean().T.to_csv(OUT/'folds.csv')
    print(res.iloc[:,:6].sort_values('NDCG10',ascending=False).round(5).to_string(index=False))
if __name__=='__main__':main()
