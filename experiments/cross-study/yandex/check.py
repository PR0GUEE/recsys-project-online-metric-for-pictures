"""Integrity checks and a matched next-day CTR diagnostic on the public data."""
from experiment import OUT, STATS, Path, read, history, np, pd, sys, ndcg

def check(df):
    assert len(df)==299880 and df.clicks.sum()==30863
    assert (df.groupby('gid').url.nunique()==10).all()
    assert (df[['click','above','below','none']].sum(axis=1)==1).all()
    assert (df.groupby('sid').day.nunique()==1).all()
    assert np.isclose(ndcg(np.arange(10),np.arange(10))[0],1)
    assert np.isclose(ndcg(np.zeros(10),np.arange(10)==9)[0],1/np.log2(11))
    for cutoff in [21,28]:
        h=history(df,cutoff)
        for v in h.values():
            assert v.to_numpy().min()>=0 and np.isfinite(v.to_numpy()).all()
        # Independent rowwise check of cumsum and inclusion-exclusion on day boundaries.
        cases=pd.concat([df[df.day==day].sample(12,random_state=11)
                         for day in [1,15,16,20,21,22,27]])
        for i,x in cases.iterrows():
            earlier=df.day<min(x.day,cutoff)
            u=df.user==x.user
            url=df.url==x.url
            q=df['query']==x['query']
            segments={'self':u&url,'exact':u&q&url,'ownother':u&~q&url,
                      'peer':(~u)&q&url,'foreign':(~u)&(~q)&url,
                      'domain':u&(df.domain==x.domain)&~url}
            for k,mask in segments.items():
                expected=df.loc[mask & earlier,STATS].sum()
                np.testing.assert_array_equal(expected,h[k].loc[i,STATS])
    print('Independent feature checks OK')

def matched(df):
    # Restrict to unique user/URL exposures on each of two successive observed days.
    keys=['user','url']
    df['num']=df.groupby('gid').click.transform('sum')
    g=df.groupby(keys+['day'],sort=False).agg(
        n=('gid','size'),query=('query','first'),rank=('rank','first'),
        click=('click','first'),good=('good','first'),above=('above','first'),
        below=('below','first'),num=('num','first')).reset_index()
    prev=g.groupby(keys).shift()
    t=g.assign(above=prev.above,same=prev['query'].eq(g['query']),
               prior_rank=prev['rank'],prior_clicks=prev.num)
    t=t[(t.n==1)&(prev.n==1)&((prev.above+prev.below)==1)]
    out=[]
    for same,part in t.groupby('same'):
        for scope,v in [('all',part),('one_click',part[part.prior_clicks==1])]:
            for minimum in [1,5]:
                cols=['prior_rank','rank']
                gt=v.groupby(cols+['above'])
                counts=gt.size().unstack().dropna()
                w=counts.min(axis=1)
                w=w[w>=minimum]
                if w.empty:
                    continue
                z=v.join((w/w.sum()).rename('w'),on=cols,how='inner')
                group=z.groupby(cols+['above'])
                for label in ['click','good']:
                    p=group[label].transform('mean')
                    weight=z.w/group[label].transform('size')
                    a,b=[(weight*z[label])[z.above==j].sum() for j in [1,0]]
                    influence=weight*(z[label]-p)*(2*z.above-1)
                    cluster=influence.groupby(z.user).sum()
                    ci=1.96*np.linalg.norm(cluster)*np.sqrt(len(cluster)/(len(cluster)-1))
                    out.append([same,scope,minimum,label,len(w),int(w.sum()),len(z),
                                len(cluster),a,b,a-b,a-b-ci,a-b+ci])
    pd.DataFrame(out,columns=['same','scope','minimum','label','cells','overlap','rows',
        'users','above','below','diff','lo','hi']).to_csv(OUT/'matched_robust.csv',index=False)

if __name__=='__main__':
    data=read(Path(sys.argv[1]))
    matched(data)
    check(data)
