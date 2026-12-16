"""KuaiSAR local replay. See RESULTS.md for source, scope and commands."""
from pathlib import Path
import sys, time, hashlib, json, platform
from collections import defaultdict
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import catboost as cb
from scoring import check,evaluate,summarize

DATA=Path(sys.argv[1])
OUT=Path(__file__).resolve().parent
SEED=3901
START=time.monotonic()
DAY=86400000
def stamp(day):
    return int(pd.Timestamp('2023-'+day,tz='Asia/Shanghai').timestamp()*1000)

SPLIT={'train':(stamp('05-28'),stamp('06-04')), 'test':(stamp('06-06'),stamp('06-10'))}
TYPES='VIDEO IMAGE_ATLAS ADVERT USER UNKNOWN LIVE COMMODITY MUSIC'.split()
SOURCES='USER_INPUT SUGGESTION HISTORY TRENDING UNKNOWN_PAGE RELATED_FEED_QUERY PLACEHOLDER'.split()

def log(*args):
    print(round(time.monotonic()-START,1),*args,flush=True)

def read():
    x=pd.read_csv(DATA/'src_inter.csv',usecols=range(8),
        dtype={'item_type':'category','keyword':'category','search_session_source':'category',
               'user_id':'int32','item_id':'int32','search_session_id':'int32'})
    x.columns=['u','s','t','source','q','i','y','type']
    if x.isna().any().any():
        raise ValueError(x.isna().sum())
    x.t=x.t.astype('int64')
    x.y=(x.y>0).astype('int8')
    tokens=[set(k.strip('[]').replace(' ','').split(','))-{'','0'} for k in x.q.cat.categories]
    x.q=x.q.cat.codes
    if not (x.groupby('s')[['u','q','t','source']].nunique().max()==1).all():
        raise ValueError('inconsistent sessions')
    return x,tokens

def gather(hkey,xkey,y):
    idx,inv=np.unique(xkey,return_inverse=True)
    loc=pd.Index(idx).get_indexer(hkey)
    n=np.bincount(loc+1,minlength=len(idx)+1)[1:]
    c=np.bincount(loc+1,weights=y,minlength=len(idx)+1)[1:]
    return n[inv],c[inv]

def addhist(F,h,x,keys,name,mask=None):
    def key(data):
        z=data[keys[0]].to_numpy(dtype='int64')
        for k in keys[1:]:
            z=z*10000000+data[k].to_numpy(dtype='int64')
        return z
    n,c=gather(key(h),key(x),h.y.to_numpy())
    if mask is not None:
        n[mask]=0
        c[mask]=0
    F[name+'_n']=n.astype('f')
    F[name+'_c']=c.astype('f')
    F[name+'_ctr']=((c+0.5)/(n+5)).astype('f')

def collaborative(h,x,k):
    # shared clicked documents, normalized by number of clickers of the bridge.
    # self-edges excluded, signal disabled on targets clicked by this entity.
    H=h[(h.y==1)&(h.i>0)]
    keys,r=np.unique(H[k],return_inverse=True)
    docs,col=np.unique(H.i,return_inverse=True)
    m=sparse.csr_matrix((np.ones(len(r),dtype='f'),(r,col)),shape=(len(keys),len(docs)))
    m.data[:]=1
    xx=pd.Index(keys).get_indexer(x[k])
    ii=pd.Index(docs).get_indexer(x.i)
    out=np.zeros(len(x),dtype='f')
    hit=np.flatnonzero((xx>=0)&(ii>=0))
    if len(hit):
        hit=hit[np.asarray(m[xx[hit],ii[hit]]).ravel()==0]
    shared=np.flatnonzero(np.asarray(m.sum(axis=0)).ravel()>1)
    b=m[:,shared]
    sim=(b.multiply(1/np.asarray(b.sum(axis=0)).ravel()).tocsr()@b.T).tocsr()
    sim.setdiag(0)
    sim.eliminate_zeros()
    # Compute only requested entries of sim @ m
    if len(hit):
        v=m.T.tocsr()
        for part in np.array_split(hit,1+len(hit)//10000):
            out[part]=np.asarray(sim[xx[part]].multiply(v[ii[part]]).sum(axis=1)).ravel()
    return out

def terms(h,x,tokens):
    # Historical *other* phrases for the candidate, including nonclick exposures.
    q=x.q.to_numpy()
    items=x.i.to_numpy()
    valid=(x.i>0)&x.i.isin(h.i)
    ids=set(x.i[valid])
    bydoc=defaultdict(list)
    for i,j,y in h.loc[h.i.isin(ids),['i','q','y']].itertuples(index=False,name=None):
        bydoc[i].append((j,y))
    out=np.zeros((4,len(x)),dtype='f')
    for a in np.flatnonzero(valid):
        t=tokens[q[a]]
        if not t:
            continue
        for j,y in bydoc[items[a]]:
            if j==q[a]: continue
            overlap=len(t&tokens[j])/len(t)
            if overlap:
                out[0,a]+=1
                out[1,a]+=y
                out[2,a]=max(out[2,a],overlap)
                out[3,a]=max(out[3,a],overlap*y)
    return dict(zip(['term_n','term_c','term_max','term_click_max'],out))

def search_features(h,x,tokens):
    F={}
    for col,levels in [('type',TYPES),('source',SOURCES)]:
        for level in levels:
            F[level]=(x[col]==level).to_numpy(dtype='f')
    F['qlen']=np.array([len(t) for t in tokens],dtype='f')[x.q]
    for keys,name in [('i','doc'),('qi','phrase'),('ui','repeat'),('u','user'),('uq','pastq')]:
        addhist(F,h,x,keys,name,(x.i==0).to_numpy() if 'i' in keys else None)
    for k,name in [('u','neighbor'),('q','expansion')]:
        F[name]=collaborative(h,x,k)
        log(name,np.count_nonzero(F[name]))
    F.update(terms(h,x,tokens))
    return F

def block(data,name):
    start,end=SPLIT[name]
    h=data[data.t < start-DAY]
    x=data[(data.t>=start)&(data.t<end)].sort_values('s').reset_index(drop=True)
    return h,x

def prepare(data,tokens):
    for name in SPLIT:
        h,x=block(data,name)
        log(name,len(h),len(x))
        F=search_features(h,x,tokens)
        np.savez(DATA/(name+'-search.npz'),**F)
        log('search ready',name)


def item_arrays(data,tokens):
    authors=np.zeros(8_000_000,dtype='i')
    cats=np.zeros_like(authors)
    docs={}
    caps={}
    for name in SPLIT:
        _,x=block(data,name)
        docs[name]=(x.i.to_numpy(),x.q.to_numpy(),x.type.isin(['VIDEO','IMAGE_ATLAS']).to_numpy())
        caps[name]=np.zeros((4,len(x)),dtype='f')
    total=0
    for part in pd.read_csv(DATA/'item_features.csv',usecols=['item_id','author_id','first_level_category_id','caption'],
                            chunksize=250000):
        total+=len(part)
        d=part.item_id.to_numpy()
        if d.max()>=len(authors):
            raise ValueError('unexpected item domain')
        authors[d]=part.author_id.fillna(0).to_numpy()
        cats[d]=part.first_level_category_id.fillna(0).to_numpy()
        text=part.caption.fillna('[]').to_numpy()
        key=pd.Index(d)
        for name,(i,q,eligible) in docs.items():
            pos=key.get_indexer(i)
            for a in np.flatnonzero((pos>=0)&eligible&(i>0)):
                seq=set(text[pos[a]].strip('[]').replace(' ','').split(','))-{'','0'}
                t=tokens[q[a]]
                hit=len(t & seq)
                caps[name][:,a]=(len(seq),hit,hit/max(len(t),1),hit/max(len(seq),1))
    log('metadata',total)
    authors[0]=cats[0]=0
    np.savez(DATA/'items.npz',author=authors,cat=cats,**caps)
    return authors,cats,caps

def enrich(data,authors,cats,caps):
    eligible=(data.i>0)&data.type.isin(['VIDEO','IMAGE_ATLAS'])
    data['a']=np.where(eligible,authors[data.i],0)
    data['g']=np.where(eligible,cats[data.i],0)
    for name in SPLIT:
        h,x=block(data,name)
        F=dict(zip(['caplen','matches','fraction','density'],caps[name]))
        for k,key in [('a','author'),('ua','myauthor'),('ug','mycat')]:
            addhist(F,h,x,k,key,(x[k[-1]]==0).to_numpy())
        np.savez(DATA/(name+'-meta.npz'),**F)
        log('enrich',name)

def feed(data,authors,cats):
    chunks=[]
    for p in pd.read_csv(DATA/'rec_inter.csv',usecols=['user_id','item_id','timestamp','click'],chunksize=400000):
        p=p[p.timestamp<SPLIT['test'][0]-DAY]
        chunks.append(pd.DataFrame(dict(i=p.item_id.astype('i'),u=p.user_id.astype('i'),
                                        t=p.timestamp.astype('int64'),y=p.click.astype('int8'))))
    r=pd.concat(chunks,ignore_index=True)
    del chunks
    log('feed rows',len(r),r.y.mean(),r.t.min(),r.t.max())
    r['a']=authors[r.i]
    r['g']=cats[r.i]
    for name in SPLIT:
        _,x=block(data,name)
        h=r[r.t<SPLIT[name][0]-DAY]
        F={}
        for k,key in [('i','feed_doc'),('ui','feed_repeat'),('ua','feed_author'),('ug','feed_cat')]:
            addhist(F,h,x,k,key,((x[k[-1]]==0)|~x.type.isin(['VIDEO','IMAGE_ATLAS'])).to_numpy())
        np.savez(DATA/(name+'-feed.npz'),**F)
        log('feed',name,len(h))

def load_features(name,parts):
    F={}
    for part in parts:
        with np.load(DATA/(name+'-'+part+'.npz')) as file:
            F.update(file)
    return F

def fit(train,test,cols,y,smoke=False):
    model=cb.CatBoostClassifier(iterations=4 if smoke else 48,depth=6,learning_rate=0.15,
                random_seed=SEED,verbose=False,allow_writing_files=False,
                loss_function='Logloss',bootstrap_type='No',random_strength=0)
    trainX=np.asfortranarray(np.column_stack([train[s][:len(y)] for s in cols]))
    testX=np.asfortranarray(np.column_stack([test[s][:200 if smoke else None] for s in cols]))
    model.fit(trainX,y)
    z=model.predict(testX,prediction_type='RawFormulaVal')
    if smoke:
        model.save_model(str(DATA/'smoke.cbm'))
        loaded=cb.CatBoostClassifier().load_model(str(DATA/'smoke.cbm'))
        np.testing.assert_allclose(z,loaded.predict(testX,prediction_type='RawFormulaVal'))
    return z

def cols(*names):
    return [k+'_'+v for k in names for v in ['n','c','ctr']]

B=TYPES+SOURCES+['qlen']
D=cols('doc')
Q=cols('phrase')
C=B+D+Q
P=cols('repeat')
U=cols('user','pastq')
W=['term_n','term_max','term_c','term_click_max']
G=['neighbor','expansion']
A=cols('author')
M=cols('myauthor','mycat')
K=['caplen','matches','fraction','density']
R=cols('feed_doc','feed_repeat','feed_author','feed_cat')
FULL=C+P+U+W+G+A+M+K

def smoke(data):
    check()
    _,x=block(data,'train')
    v=load_features('train',['search'])
    fit(v,v,C+P+U+W+G,x.y.to_numpy()[:50000],True)
    log('smoke passed')

CONFIG=[
 ('types','random',B),
 ('views','types',B+['doc_n']),
 ('document','views',B+D),
 ('exact_views','document',B+D+['phrase_n']),
 ('core','exact_views',C),
 ('repeat_views','core',C+['repeat_n']),
 ('repeat','repeat_views',C+P),
 ('history','repeat',C+P+U),
 ('term_views','core',C+W[:2]),
 ('terms','term_views',C+W),
 ('neighbors','core',C+G[:1]),
 ('other_phrases','core',C+G[1:]),
 ('combined','core',C+P+U+W+G),
 ('caption_length','core',C+K[:1]),
 ('caption','caption_length',C+K),
 ('authors','core',C+A),
 ('personal_authors','authors',C+A+M),
 ('full_search','combined',FULL),
 ('feed_views','full_search',FULL+R[::3]),
 ('feed','feed_views',FULL+R),
 ('feed_direct','full_search',FULL+R[:6]),
 ('feed_interests','full_search',FULL+R[6:]),
]
EXTRA=[('document','types'),('core','document'),('repeat','core'),('history','core'),
       ('terms','core'),('caption','core'),('full_search','core'),('feed','full_search'),
       ('feed','core'),('feed','random')]

def slices(x,F):
    sid=x.s.to_numpy()
    idx=np.flatnonzero(np.r_[True,sid[1:]!=sid[:-1]])
    def anyof(mask):
        return np.logical_or.reduceat(np.asarray(mask),idx)
    ad=anyof(F['ADVERT']>0)
    rep=anyof(F['repeat_n']>0)
    pastclick=anyof(F['repeat_c']>0)
    newq=~anyof(F['phrase_n']>0)
    fresh=~anyof(F['doc_n']>0)
    typed=anyof(F['USER_INPUT']>0)
    hist=anyof(F['HISTORY']>0)
    return dict(user=x.u.to_numpy()[idx],all=np.ones(len(idx),bool),
        clicked=anyof(x.y>0),many=np.diff(np.r_[idx,len(x)])>10,
        clean=~anyof(x.duplicated(['s','i'],keep=False)|(x.i==0)),
        typed=typed,suggested=anyof(F['SUGGESTION']>0),history=hist,
        ads=ad,ads_typed=ad&typed,ads_history=ad&hist,no_ads=~ad,
        repeat=rep,repeat_clicked=pastclick,repeat_unclicked=rep&~pastclick,
        repeat_typed=rep&typed,repeat_history=rep&hist,no_repeat=~rep,
        cold_user=~anyof(F['user_n']>0),cold_items=fresh,no_phrase_doc=newq,
        term=anyof(F['term_n']>0),caption=anyof(F['matches']>0),
        neighbors=anyof(F['neighbor']>0),other_phrases=anyof(F['expansion']>0),
        myauthor=anyof(F['myauthor_n']>0),feed_seen=anyof(F['feed_repeat_n']>0),
        feed_author=anyof(F['feed_author_n']>0),
        **{f'day{d}':anyof((x.t>=stamp(f"06-0{d}"))&(x.t<stamp(f"06-0{d}")+DAY)) for d in range(6,10)})

def experiments(data):
    _,train=block(data,'train')
    _,x=block(data,'test')
    y=train.y.to_numpy()
    sid=x.s.to_numpy()
    parts=['search','meta','feed']
    V=load_features('train',parts)
    F=load_features('test',parts)
    info=slices(x,F)
    ads=F['ADVERT']
    scores={}
    comparisons=[]
    def record(label,z,base):
        scores[label]=evaluate(sid,x.y.to_numpy(),z,ads)
        comparisons.append((label,base))
    record('random',np.zeros(len(sid)),'random')
    for label,base,features in CONFIG:
        log('fit',label)
        z=fit(V,F,features,y)
        record(label,z,base)
        if label=='core':
            for key,mask in [('ad',ads>0),('repeat',F['repeat_n']>0),('prior_click',F['repeat_c']>0)]:
                for sign,action in [(1,'boost'),(-1,'penalty')]:
                    record(action+'_'+key,z+sign*mask,'core')
            order=np.lexsort((np.random.default_rng(SEED).random(len(sid)),sid))
            record('shuffle_control',z[order],'random')
    table=summarize(info,scores,comparisons+EXTRA)
    table.to_csv(OUT/'metrics.csv',index=False,float_format='%.9f')
    audit={}
    for name in SPLIT:
        h,d=block(data,name)
        agg=d.groupby('s').y.max()
        audit[name]=dict(rows=len(d),sessions=d.s.nunique(),users=d.u.nunique(),positive_rows=int(d.y.sum()),
            zero_click=int((agg==0).sum()),history_rows=len(h),history_end_ms=int(h.t.max()),
            begin_ms=int(d.t.min()),end_ms=int(d.t.max()),padding=int((d.i==0).sum()),
            duplicate_rows=int(d.duplicated(['s','i']).sum()))
    audit['source']=dict(rows=len(data),sessions=data.s.nunique(),users=data.u.nunique(),phrases=data.q.nunique())
    audit['overlap']=dict(users=len(set(train.u)&set(x.u)),sessions=len(set(train.s)&set(x.s)))
    audit['runtime']={m.__name__:m.__version__ for m in [np,pd,scipy,cb]}
    audit['runtime'].update(python=sys.version.split()[0],platform=platform.platform(),seed=SEED,
                            elapsed_seconds=round(time.monotonic()-START,2))
    audit['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [OUT/'experiment.py',OUT/'scoring.py',OUT/'metrics.csv']}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,default=int)+'\n')
    log('done')

if __name__=='__main__':
    data,tokens=read()
    prepare(data,tokens)
    smoke(data)
    authors,cats,caps=item_arrays(data,tokens)
    enrich(data,authors,cats,caps)
    feed(data,authors,cats)
    experiments(data)
