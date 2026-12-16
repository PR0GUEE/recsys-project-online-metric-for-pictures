"""Separate side-of-click effects from learning more from near pairs."""
import pandas as pd
import numpy as np
from catboost import CatBoostRanker,Pool
from common import OUT,Evaluation
from transfer import inputs
def main():
    a,b,x,z,group,pairs,old=inputs()
    i,j=pairs.T
    gap=a.position.values[i]-a.position.values[j]
    profile=pd.read_csv(OUT.parent/'adserp/pairs.csv')
    r=profile.query("layout=='gap' and scope=='all' and outcome=='read'").sort_values('d')
    d=np.clip(np.abs(gap)-1,0,4)
    left,right=r.above.values[d],r.below.values[d]
    harmonic=2*left*right/(left+right)
    weights={'flat':old['flat'],'direct':old['gaze_200'],'mean':(left+right)/2,
             'min':np.minimum(left,right),'harmonic':harmonic,
             'simple_near':1/(1+abs(gap)),'inverse_direction':np.where(gap>0,right,np.where(gap<0,left,(left+right)/2))}
    e=Evaluation(b)
    scores=dict(qilin=e.base,frozen=e.score(np.load('history/sparse.npz')['click_both']))
    rows=[]
    for name,w in weights.items():
        w=w/w.mean()
        for k,sub in [('all',gap!=0),('1',abs(gap)==1),('2',abs(gap)==2),('3',abs(gap)==3),('4',abs(gap)==4),('5+',abs(gap)>=5)]:
            hi=gap[sub]<0
            rows.append(dict(model=name,gap=k,pairs=len(hi),upper_wins=hi.sum(),lower_wins=(~hi).sum(),
                weighted_upper=np.average(hi,weights=w[sub]),mean_weight=w[sub].mean()))
        data=Pool(x,label=(a.click.values>0).astype(float),group_id=group,pairs=pairs,pairs_weight=w)
        model=CatBoostRanker(loss_function='PairLogit',iterations=80,depth=5,learning_rate=.09,
             random_seed=211,l2_leaf_reg=4,bootstrap_type='No',random_strength=0,verbose=False,allow_writing_files=False)
        pred=model.fit(data).predict(z)
        scores[name]=e.score(pred)
        print(name,rows[-6],scores[name].mean(0)[:3],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'orientation.csv',index=False)
    e.report(scores,['qilin','flat','direct','frozen'],'symmetric')
if __name__=='__main__':main()
