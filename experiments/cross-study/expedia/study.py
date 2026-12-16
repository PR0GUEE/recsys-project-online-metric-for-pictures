"""Expedia 2013, VU DM. Input: byte range 0-268435455 incl.; save only aggregates."""
from pathlib import Path
import sys, hashlib, platform, json, time
import numpy as np
import pandas as pd
import catboost as cb

SOURCE = 'https://huggingface.co/datasets/Looong/DMT_Assignment_2/resolve/81aed772be0935590e9959b8e399836b945cd928/training_set_VU_DM.csv'
SHA = '1f9f46c4808ca03bf1f3b0849b8f2ab463d848414da8714e3477cfaf8ae8a8e7'
FEATURES = '''visitor_hist_starrating visitor_hist_adr_usd prop_starrating prop_review_score
prop_brand_bool prop_location_score1 prop_location_score2 prop_log_historical_price
price_usd promotion_flag srch_length_of_stay srch_booking_window srch_adults_count
srch_children_count srch_room_count srch_saturday_night_bool srch_query_affinity_score
orig_destination_distance'''.split()
REL = ['prop_starrating', 'prop_review_score', 'prop_location_score1',
       'prop_location_score2', 'price_usd', 'prop_log_historical_price']
INFO = 'srch_id date_time prop_id position random_bool click_bool booking_bool'.split()
CONFIG = dict(iterations=80, learning_rate=.12, depth=6, l2_leaf_reg=3, verbose=False,
              allow_writing_files=False, task_type='CPU')
SEEDS = (13, 37)
VARIANTS = ('click','skip3','skip025','skip_only','deep_click','tilt','booking',
            'booking5','no_relative','no_promo','random_train','ordinary_train',
            'pair_click','pair_skip','pair_skip_only','pair_book','shuffle')
BASE = 'click'


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def read(path):
    assert sha(path) == SHA
    d = pd.read_csv(path, usecols=INFO+FEATURES, dtype={k:'float32' for k in FEATURES})
    assert d.srch_id.is_monotonic_increasing
    d = d[d.srch_id < d.srch_id.iloc[-1]].copy()  # last request is incomplete
    assert not d.duplicated(['srch_id','prop_id']).any()
    assert not d.duplicated(['srch_id','position']).any()
    assert d.groupby('srch_id')[['date_time','random_bool']].nunique().max().max() == 1
    assert not d[INFO].isna().any().any()
    assert d[['random_bool','click_bool','booking_bool']].isin([0,1]).all().all()
    assert (d.booking_bool<=d.click_bool).all()
    d['day'] = d.date_time.str[:10]
    group = d.groupby('srch_id',sort=False)
    d['depth'] = group.position.rank().astype(int)
    d['length'] = group.prop_id.transform('size')
    return d


def features(d):
    # All comparisons are within the current, already available set of hotels.
    x = d[FEATURES].copy()
    rank = d.groupby('srch_id',sort=False)[REL].rank(pct=True)
    x = pd.concat([x,rank.add_prefix('pct_')],axis=1)
    x['price_ratio'] = d.price_usd / d.groupby('srch_id').price_usd.transform('median').replace(0,np.nan)
    x['delta_stars'] = d.prop_starrating - d.visitor_hist_starrating
    return x.astype('float32')


def pairs(d):
    pos = np.flatnonzero(d.click_bool)
    neg = np.flatnonzero(d.click_bool==0)
    frame = pd.DataFrame({'query':d.srch_id.to_numpy(), 'idx':np.arange(len(d))})
    links = frame.iloc[pos].merge(frame.iloc[neg],on='query')
    pair = links[['idx_x','idx_y']].to_numpy(dtype=np.int32)
    assert (d.srch_id.to_numpy()[pair[:,0]]==d.srch_id.to_numpy()[pair[:,1]]).all()
    depth = d.depth.to_numpy()
    return pair,depth[pair[:,0]]>depth[pair[:,1]]


def fit(name,seed,tr,x,z,pre,smoke):
    y = tr.click_bool.to_numpy().copy()
    b = tr.booking_bool.to_numpy()
    idx = np.arange(len(tr))
    w = np.ones(len(y))
    cols = list(x)
    g = tr.srch_id
    depth = tr.depth.to_numpy()
    below = depth>tr.depth.where(y==1,0).groupby(g).transform('max').to_numpy()
    if name == 'booking' or name == 'pair_book':
        y = b
    if name == 'booking5':
        w[b==1] = 5
    if name == 'skip3':
        w[(y==0)&~below] = 3
    if name == 'skip025':
        w[below] = .25
    if name == 'skip_only':
        idx = idx[~below]
    if name == 'deep_click':
        w[y==1] = np.where(depth[y==1]>10,3.,1.)
    if name == 'tilt':
        # Heuristic, not a causal propensity: top vs bucket CTR in long random train lists.
        bucket = pd.cut(tr.depth,[0,3,10,20,100],labels=False)
        take = (tr.random_bool==1)&(tr.length>=25)
        rates = tr[take].groupby(bucket[take]).click_bool.mean()
        w[y==1] = (rates.loc[0]/bucket.map(rates)).clip(1,5).to_numpy()[y==1]
    if name == 'no_relative':
        cols = FEATURES
    if name == 'no_promo':
        cols.remove('promotion_flag')
    if name == 'random_train' or name == 'ordinary_train':
        idx = idx[tr.random_bool.to_numpy()==int(name=='random_train')]
    if name == 'shuffle':
        rng = np.random.default_rng(seed)
        y = y[np.lexsort((rng.random(len(tr)),g.to_numpy()))]
    config = dict(CONFIG, random_seed=seed)
    if smoke:
        config['iterations'] = 3
    if name.startswith('pair_'):
        args = {}
        if name != 'pair_book':
            pair, skip = pre
            if name == 'pair_skip_only':
                pair = pair[skip]
            args['pairs'] = pair
            if name == 'pair_skip':
                args['pairs_weight'] = np.where(skip,3.,1.)
        data = cb.Pool(x,label=y,group_id=g.to_numpy(),**args)
        model = cb.CatBoostRanker(loss_function='PairLogit',**config).fit(data)
        return model.predict(z)
    model = cb.CatBoostClassifier(loss_function='Logloss',**config)
    model.fit(x[cols].iloc[idx],y[idx],sample_weight=w[idx])
    return model.predict_proba(z[cols])[:,1]


def ndcg(d,pred):
    # Dense ranking of all recorded candidates. Ties use a fixed pseudo-random hash.
    q = d.srch_id.to_numpy()
    tie = pd.util.hash_pandas_object(d[['srch_id','prop_id']],index=False).to_numpy()
    perm = np.lexsort((tie,-pred,q))
    starts = np.flatnonzero(np.r_[True,q[1:]!=q[:-1]])
    lens = np.diff(np.r_[starts,len(q)])
    rank = np.arange(len(q))-np.repeat(starts,lens)+1
    discount = (rank<=10)/np.log2(1+rank)
    ideal = np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    result = {}
    for key in ['click','booking']:
        y = d[key+'_bool'].to_numpy(dtype=int)
        total = np.add.reduceat(y,starts)
        dcg = np.add.reduceat(y[perm]*discount,starts)
        idcg = ideal[np.minimum(total,10)]
        result[key] = np.divide(dcg,idcg,out=np.full_like(dcg,np.nan),where=idcg>0)
    return result


def summarize(test,preds,seed):
    scores = {key:ndcg(test,p) for key,p in preds.items()}
    qq = test.drop_duplicates('srch_id')
    rows = []
    rng = np.random.default_rng(20261216)
    for target in ['booking','click']:
        base = scores[BASE][target]
        for mode,mask in [('all',np.ones(len(qq),bool)),('random',qq.random_bool==1),
                          ('ordinary',qq.random_bool==0),('long_random',(qq.random_bool==1)&(qq.length>=25))]:
            ok = np.asarray(mask) & np.isfinite(base)
            day = pd.factorize(qq.day[ok])[0]
            cnt = np.bincount(day)
            weights = rng.multinomial(len(cnt),np.ones(len(cnt))/len(cnt),size=3000)
            den = weights@cnt
            for name,sc in scores.items():
                ref = [BASE]
                if name in ['pair_skip','pair_skip_only']:
                    ref.append('pair_click')
                for control in ref:
                    vals = sc[target][ok]
                    diff = vals-scores[control][target][ok]
                    lo,hi = np.quantile((weights@np.bincount(day,weights=diff))/den,[.025,.975])
                    rows.append([seed,mode,target,len(vals),name,control,vals.mean(),diff.mean(),lo,hi])
    return pd.DataFrame(rows,columns='seed slice target requests model control ndcg10 delta lo95 hi95'.split())


def profiles(d):
    # Condition on long lists, then compare equal-size blocks on exactly the same requests.
    subset = d[d.length>=25].copy()
    subset['block'] = ((subset.depth-1)//5+1).clip(upper=6)
    subset['price_pct'] = subset.groupby('srch_id').price_usd.rank(pct=True)
    cols = ['random_bool','block']
    data = subset.groupby(cols).agg(rows=('prop_id','size'),requests=('srch_id','nunique'),
         clicks=('click_bool','sum'),books=('booking_bool','sum'),click_rate=('click_bool','mean'),
         book_rate=('booking_bool','mean'),price_pct=('price_pct','mean'),
         promo=('promotion_flag','mean'),stars=('prop_starrating','mean'))
    data['book_per_click'] = data.books/data.clicks
    data.to_csv('depth.csv')
    rows = []
    for mode,s in subset[subset.block.isin([1,5])].groupby('random_bool'):
        tab = s.groupby(['day','block'])[['click_bool','booking_bool']].sum().unstack()
        n = s.groupby('day').size().to_numpy()/2
        rng = np.random.default_rng(314)
        weights = rng.multinomial(len(n),np.ones(len(n))/len(n),size=3000)
        c,b = tab.click_bool.to_numpy(),tab.booking_bool.to_numpy()
        for name,val,den in [('click',c,n[:,None]),('booking',b,n[:,None]),('book_per_click',b,c)]:
            v = val.sum(axis=0)/den.sum(axis=0)
            boot = (weights@val)/(weights@den)
            lo,hi = np.quantile(boot[:,0]-boot[:,1],[.025,.975])
            rows.append([mode,name,v[0],v[1],v[0]-v[1],lo,hi])
    pd.DataFrame(rows,columns='random_bool metric top5 ranks21to25 delta lo95 hi95'.split()).to_csv('depth_diff.csv',index=False)


def main(path,smoke):
    start = time.monotonic()
    d = read(path)
    tr = d[d.day<'2013-04-24'].reset_index(drop=True)
    te = d[d.day>='2013-05-01'].reset_index(drop=True)
    assert not set(tr.srch_id)&set(te.srch_id)
    if smoke:
        te = tr[tr.srch_id.between(2500,3500)].copy()
        tr = tr[tr.srch_id<2500].copy()
    else:
        d['split'] = np.select([d.day<'2013-04-24',d.day>='2013-05-01'],['train','test'],default='gap')
        d['cold'] = ~d.prop_id.isin(tr.prop_id)
        split = d.groupby(['split','random_bool']).agg(start=('day','min'),end=('day','max'),
               rows=('prop_id','size'),requests=('srch_id','nunique'),clicks=('click_bool','sum'),
               books=('booking_bool','sum'),cold_rows=('cold','sum'))
        clicked = d[d.click_bool==1].groupby(['split','random_bool']).srch_id.nunique()
        split['clicked_requests'] = clicked
        split['booked_requests'] = d[d.booking_bool==1].groupby(['split','random_bool']).srch_id.nunique()
        split.to_csv('split.csv')
        profiles(te)
    del d
    x,z = features(tr),features(te)
    pre = pairs(tr)
    results,avg = [],{}
    for seed in SEEDS[:1] if smoke else SEEDS:
        preds = {'logged':-te.position.to_numpy(), 'price':-te.price_usd.to_numpy(),
                 'random':np.random.default_rng(42).random(len(te))}
        for name in VARIANTS:
            print(seed,name,round(time.monotonic()-start,1),flush=True)
            preds[name] = fit(name,seed,tr,x,z,pre,smoke)
            assert np.isfinite(preds[name]).all()
        for k,v in preds.items():
            avg[k] = avg.get(k,0) + v/len(SEEDS)
        results.append(summarize(te,preds,seed))
    if smoke:
        print('smoke ok')
        return
    results.append(summarize(te,avg,'ensemble'))
    pd.concat(results).to_csv('metrics.csv',index=False,float_format='%.9f')
    np.savez(path.parent/'preds.npz',**avg)
    meta = dict(source=SOURCE,sha256=SHA,range='0-268435455',code_sha256=sha(__file__),
                seeds=SEEDS,config=CONFIG,variants=VARIANTS,features=list(x),
                pairs=len(pre[0]),skip_pairs=int(pre[1].sum()),platform=platform.platform(),
                python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
                catboost=cb.__version__,seconds=time.monotonic()-start,
                artifacts={k:sha(k) for k in ['split.csv','depth.csv','depth_diff.csv','metrics.csv']})
    Path('run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]),'--smoke' in sys.argv)
