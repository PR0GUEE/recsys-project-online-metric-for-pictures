"""Offline reranking on a public prefix of the 2013 training data. No raw data exported."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

OUT = Path(__file__).resolve().parent
SEED = 4107
STATS = ['views','click','good','long','above','below','none','rank']

def read(raw):
    q = pd.read_csv(raw/'queries.tsv',sep='\t',header=None,
                    names=['sid','time','event','page','query','terms',*range(10)])
    c = pd.read_csv(raw/'clicks.tsv',sep='\t',header=None,
                    names=['sid','time','event','page','url'])
    m = pd.read_csv(raw/'metadata.tsv',sep='\t',header=None,
                    names=['sid','event','day','user','extra'])
    # Truncated prefix of the queries file. Remove its last session in full.
    end = q.sid.max()
    q = q[q.sid < end].merge(m[['sid','day','user']],on='sid',validate='m:1')
    c = c[c.sid < end].copy()
    print('queries, sessions, users, unique queries, clicks',len(q),q.sid.nunique(),
          q.user.nunique(),q['query'].nunique(),len(c),flush=True)
    # A click can refer to an earlier SERP even after another query.
    # Measure gap to the next recorded event, preserving page and source order in ties.
    events = pd.concat([q[['sid','time','event','page']],c],ignore_index=True)
    events = events.sort_values(['sid','time','page','event'],ascending=[True,True,True,False])
    events['gap'] = events.groupby('sid').time.shift(-1)-events.time
    c = events[events.event=='C'].copy()
    c['grade'] = np.select([c.gap.isna() | (c.gap>=400),c.gap>=50],[2,1],0)
    c['measured'] = (c.gap>=50).astype(int)
    key = ['sid','page','url']
    actions = c.groupby(key,as_index=False).agg(grade=('grade','max'),measured=('measured','max'),
                                               clicks=('time','size'))
    df = q[['sid','page','query','day','user']].loc[q.index.repeat(10)].reset_index(drop=True)
    df[['url','domain']] = np.array([s.split(',') for s in q[list(range(10))].values.ravel()],int)
    df['rank'] = np.tile(np.arange(1,11),len(q))
    df['gid'] = np.repeat(q.index,10)
    df = df.merge(actions,on=key,how='left',validate='1:1').fillna(0)
    print('events matched, unique clicked, terminal, tied, click-free, grade-free',
          int(df.clicks.sum()),len(actions),c.gap.isna().sum(),(c.gap==0).sum(),
          (df.groupby('gid').clicks.max()==0).sum(),(df.groupby('gid').grade.max()==0).sum(),flush=True)
    df['click'] = (df.clicks>0).astype(int)
    df['good'] = (df.grade>0).astype(int)
    df['long'] = (df.grade==2).astype(int)
    deep = (df['rank']*df.click).groupby(df.gid).transform('max')
    df['above'] = ((df['rank']<deep)&(df.click==0)).astype(int)
    df['below'] = ((df['rank']>deep)&(deep>0)).astype(int)
    df['none'] = (deep==0).astype(int)
    df['views'] = 1
    return df.sort_values(['day','gid','rank'],ignore_index=True)

def past(df, keys):
    # All observations on the same day share the same historical snapshot.
    cols = STATS+(['residual'] if 'residual' in df else [])
    g = df.groupby(keys+['date'],sort=False)[cols].sum()
    prior = g.groupby(level=list(range(len(keys))),sort=False).cumsum()-g
    return df[keys+['date']].join(prior,on=keys+['date'])[cols].astype('float32')

def history(df, cutoff):
    df['date'] = df.day.clip(upper=cutoff)
    exact = past(df,['user','query','url'])
    own = past(df,['user','url'])
    match = past(df,['query','url'])-exact
    oth = past(df,['url'])-match-own
    person_domain = past(df,['user','domain'])-own
    # Mutually exclusive URL histories. Domain history excludes the same URL.
    h = {'self':own, 'exact':exact,'ownother':own-exact,'domain':person_domain,
         'peer':match, 'foreign':oth}
    for v in h.values():
        v['ctr'] = v.click/(v.views+1)
        v['quality'] = (v.good+v.long)/(v.views+1)
        v['avg_rank'] = v['rank']/v.views.clip(lower=1)
    return h

def reactions(df):
    # Consecutive observed user/URL days, one observation per day to avoid pairing
    # queries whose within-day order is unknown. Omit ambiguous multi-show days.
    keys = ['user','url']
    g = df.groupby(keys+['day'],sort=False).agg(
        n=('gid','size'),query=('query','first'),rank=('rank','first'),
        click=('click','first'),good=('good','first'),above=('above','first'),
        below=('below','first'),none=('none','first')).reset_index()
    prev = g.groupby(keys).shift()
    state = np.select([prev.good.eq(1),prev.click.eq(1),prev.above.eq(1),prev.below.eq(1)],
                      ['good','short','above','below'],'none')
    t = g.assign(state=state,same=prev['query'].eq(g['query']),
                 prior_rank=prev['rank'],lag=g.day-prev.day)
    t = t[(t.n==1)&(prev.n==1)]
    t.groupby(['same','state']).agg(
        pairs=('click','size'),users=('user','nunique'),mean_prev=('prior_rank','mean'),
        mean_now=('rank','mean'),next_ctr=('click','mean'),next_good=('good','mean'),
        lag=('lag','mean')).to_csv(OUT/'next_day.csv')
    # Matched means in cells with both states, weighted by min(cell counts).
    out=[]
    for same, tt in t.groupby('same'):
        for cols in [['rank'],['prior_rank','rank']]:
            s = tt[tt.state.isin(['above','below'])].groupby(cols+['state']).click.agg(['mean','size']).unstack().dropna()
            w=s['size'].min(axis=1)
            if w.sum():
                a,b=np.average(s['mean'][['above','below']],axis=0,weights=w)
                out.append((same,'+'.join(cols),len(s),int(w.sum()),a,b,a-b))
    pd.DataFrame(out,columns=['same','matched','cells','overlap_weight','ctr_above','ctr_below','delta']).to_csv(
        OUT/'matched.csv',index=False)
    test=df[df.day>=21]
    test.groupby('rank').agg(views=('views','sum'),ctr=('click','mean'),good=('good','mean'),
                             grade2=('long','mean')).to_csv(OUT/'rank.csv')

def ndcg(score,y):
    # Stable ties preserve input display order. Macro over positive pages.
    gain = (2.**y.reshape(-1,10)-1)
    discounts = 1/np.log2(np.arange(2,12))
    order = np.argsort(-score.reshape(-1,10),kind='stable')
    dcg = (np.take_along_axis(gain,order,axis=1)*discounts).sum(axis=1)
    ideal = (np.sort(gain,axis=1)[:,::-1]*discounts).sum(axis=1)
    return np.divide(dcg,ideal,out=np.full_like(dcg,np.nan),where=ideal>0)

def clustered(diff,groups):
    keep=np.isfinite(diff)
    d=diff[keep]
    _,inv=np.unique(groups[keep],return_inverse=True)
    resid=np.bincount(inv,weights=d-d.mean())
    count=len(resid)
    half=1.96*np.linalg.norm(resid)/len(d)*np.sqrt(count/(count-1))
    return d.mean(),d.mean()-half,d.mean()+half

def fit(df,h,train,predict,groups,loss='rmse',detail='all',seed=SEED,use_rank=True,weights=None):
    cols = {'click':['views','click','ctr','avg_rank'],
            'base':['views','click','ctr','avg_rank','good','long','quality'],
            'all':list(h['self'].columns)}[detail]
    X=pd.concat([df[['rank']].astype('float32')]+[h[k][cols].add_prefix(k+'_') for k in groups],axis=1)
    if not use_rank:
        X=X.drop(columns="rank")
    args=dict(iterations=90,depth=5,learning_rate=.09,l2_leaf_reg=4,
              random_seed=seed,verbose=False,allow_writing_files=False)
    if loss in ('rmse','binary','gain'):
        y={'rmse':df.grade,'binary':df.click,'gain':2**df.grade-1}[loss]
        model=CatBoostRegressor(**args)
        model.fit(X.loc[train],y[train])
    else:
        d=df.loc[train]
        clicked=d.click.to_numpy().reshape(-1,10)
        good=d.good.to_numpy().reshape(-1,10)
        grade=d.grade.to_numpy().reshape(-1,10)
        if loss=='graded':
            k,pos,neg=np.where(grade[:,:,None]>grade[:,None,:])
            w=grade[k,pos]-grade[k,neg]
        else:
            positives=good if loss=='good' else clicked
            k,pos,neg=np.where((positives[:,:,None]>0)&(clicked[:,None,:]==0))
            w=np.where(neg<pos,{'strong':4.,'weak':.25,'only':1.}.get(loss,1.),
                       0. if loss=='only' else 1.)
        if weights is not None:
            gap=np.minimum(np.abs(neg-pos),5)-1
            w=weights[gap,(neg>pos).astype(int)]
        # Keep total pair mass comparable, including the skip-only variant.
        w=w/w.mean()
        ii=w>0
        pool=Pool(X.loc[train],d.grade,group_id=d.gid,
                  pairs=np.c_[10*k+pos,10*k+neg][ii],pairs_weight=w[ii])
        model=CatBoostRanker(loss_function='PairLogit',**args)
        model.fit(pool)
    return model.predict(X.loc[predict])

def models(df,h,train,predict):
    core=['self','domain','peer','foreign']
    configs={
        'rank_only':[], 'peer_same':['peer'],'peer_other':['foreign'],
        'peers':['peer','foreign'],'self_url':['self'],'self_exact':['exact'],
        'self_other':['ownother'],'self_domain':['domain'],'personal':['self','domain'],
        'personal_same':['self','domain','peer'],'personal_other':['self','domain','foreign'],
        'all':core,'split_queries':['exact','ownother','domain','peer','foreign']}
    for name,groups in configs.items():
        yield name,fit(df,h,train,predict,groups,detail='base')
    for name,loss,detail in [('click_history','rmse','click'),('skip_history','rmse','all'),
                             ('click_target','binary','base'),('exp_gain','gain','base')]:
        yield name,fit(df,h,train,predict,core,loss,detail)
    for loss in ['equal','strong','weak','only','good','graded']:
        yield 'pair_'+loss,fit(df,h,train,predict,core,loss,'base')

def rules(df,h,predict):
    r=-np.log2(1+df['rank'][predict].to_numpy())
    own=h['self'].loc[predict]
    hit=own.quality.to_numpy()
    a=own.above.to_numpy()/(own.views.to_numpy()+1)
    b=own.below.to_numpy()/(own.views.to_numpy()+1)
    yield 'rank',r
    for boost in [.5,1,2,4,8]:
        base=r+boost*hit
        yield 'boost_'+str(boost),base
        for sign in [-1,1]:
            for strength in [.25,.5,1,2]:
                for label,sig in [('above',a),('below',b),('both',a+b)]:
                    yield f'boost_{boost}_{label}_{sign*strength}',base+sign*strength*sig

def evaluate(df,h,test,scores,controls,tag):
    d=df.loc[test]
    first=d.iloc[::10]
    users=first.user.to_numpy()
    queries=first['query'].to_numpy()
    y=d.grade.to_numpy()
    full={k:ndcg(v,y) for k,v in scores.items()}
    for key in ['click','measured']:
        for name,score in scores.items():
            controls[name][key]=np.nanmean(ndcg(score,d[key].to_numpy()))
    coverage={key:(val.views[test].to_numpy().reshape(-1,10)>0).any(axis=1)
              for key,val in h.items()}
    active=np.isfinite(full['rank'])
    print(tag,'pages/users, positive pages/users',len(users),len(set(users)),active.sum(),
          len(set(users[active])),flush=True)
    for name,a in full.items():
        control=controls[name]['control']
        baseline=full[control]
        diff=a-baseline
        delta,lo,hi=clustered(diff,users)
        _,ql,qh=clustered(diff,queries)
        controls[name].update(ndcg=np.nanmean(a),delta=delta,lo=lo,hi=hi,qlo=ql,qhi=qh,
                              vs_rank=np.nanmean(a-full['rank']),
                              wins=(diff>1e-10).sum(),losses=(diff< -1e-10).sum())
    pd.DataFrame.from_dict(controls,orient='index').rename_axis('model').to_csv(OUT/f'{tag}.csv')
    cuts={'all':np.ones_like(active),**coverage,'cold_url':~coverage['self'],
          'foreign_only':coverage['foreign'] & ~coverage['self'] & ~coverage['peer'],
          'personal_click':(h['self'].click[test].to_numpy().reshape(-1,10)>0).any(axis=1)}
    for day in first.day.unique():
        cuts['day'+str(day)]=first.day.to_numpy()==day
    comparisons=[('personal','rank'),('all','personal_same'),('skip_history','all'),
                 ('all','peers'),('all','rank'),('pair_strong','pair_equal'),
                 ('pair_weak','pair_equal'),('pair_only','pair_equal'),
                 ('selected','rank'),('selected','all')]
    rows=[]
    for label,mask in cuts.items():
        k=mask & active
        for name,ref in comparisons:
            a,b=full[name][k],full[ref][k]
            rows.append((label,name,ref,mask.sum(),k.sum(),len(set(users[k])),a.mean(),b.mean(),
                         *clustered(a-b,users[k])))
    pd.DataFrame(rows,columns=['slice','model','reference','pages','positive','users','ndcg',
                               'ref_ndcg','delta','lo','hi']).to_csv(OUT/(tag+'_slices.csv'),index=False)

def experiment(raw):
    df=read(raw)
    reactions(df)
    train=(df.day<=15)
    valid=df.day.between(16,20)
    test=df.day>=21
    h=history(df,28)
    val={}
    for gen in [rules(df,h,valid),models(df,h,train,valid)]:
        for name,score in gen:
            val[name]=np.nanmean(ndcg(score,df.grade[valid].to_numpy()))
    pd.Series(val,name='val_ndcg').rename_axis('model').to_csv(OUT/'validation.csv')
    winner=max(val,key=val.get)
    simple=max((k for k in val if k.startswith('boost_') and k.count('_')==1),key=val.get)
    print('validation winner, rule',winner,val[winner],simple,val[simple],flush=True)
    picks={simple}
    for scope in ['above','below','both']:
        for direction in [-1,1]:
            picks.add(max((k for k in val if k.startswith(simple+'_'+scope+'_') and
                           float(k.split('_')[-1])*direction>0),key=val.get))
    for tag in ['rolling','frozen']:
        if tag=='frozen':
            h=history(df,21)
        scores={k:v for k,v in rules(df,h,test) if k in picks|{winner,'rank'}}
        scores.update(models(df,h,~test,test))
        scores['selected']=scores[winner]
        controls={}
        for name in scores:
            ref='rank'
            if name in ['split_queries','skip_history','click_history','click_target','exp_gain','pair_equal']:
                ref='all'
            elif name.startswith('pair_'):
                ref='pair_equal'
            elif name.startswith('boost_') and name!=simple:
                ref=simple
            elif name=='all':
                ref='personal_same'
            controls[name]={'control':ref,'val':val.get(name,val[winner])}
        evaluate(df,h,test,scores,controls,tag)

if __name__=='__main__':
    experiment(Path(sys.argv[1]))
