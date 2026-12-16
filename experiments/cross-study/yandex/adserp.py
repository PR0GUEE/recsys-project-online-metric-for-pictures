"""Exploratory cross-dataset weights. No tuning on Yandex scores."""
from experiment import OUT, Path, read, history, np, pd, sys, ndcg, clustered, fit

df=read(Path(sys.argv[1]))
h=history(df,28)
table=pd.read_csv(OUT.parent/'adserp/pairs.csv')
table=table[(table.layout=='gap')&(table.scope=='all')]
out=[]
for split,a,b in [('test',20,27),('validation',15,20)]:
    train=df.day<=a
    pred=df.day.between(a+1,b)
    users=df.user[pred].to_numpy()[::10]
    y=df.grade[pred].to_numpy()
    for name in ['flat','read','look','read500']:
        weights=None if name=='flat' else table[table.outcome==name].set_index('d').loc[
            [1,2,3,4,5],['above','below']].to_numpy()
        score=fit(df,h,train,pred,['self','domain','peer','foreign'],
                  loss='equal',detail='base',weights=weights)
        m=ndcg(score,y)
        if name=='flat':
            ref=m
        row=[split,name,np.isfinite(m).sum(),np.nanmean(m),*clustered(m-ref,users)]
        print(row,flush=True)
        out.append(row)
    pd.DataFrame(out,columns=['split','weights','positive','ndcg','delta','lo','hi']).to_csv(
        OUT/'adserp.csv',index=False)
