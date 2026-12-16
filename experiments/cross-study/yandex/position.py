"""Exploratory: drop the displayed rank, preserving historical ranks."""
from experiment import OUT, Path, read, history, np, pd, sys, ndcg, clustered, fit

df=read(Path(sys.argv[1]))
h=history(df,28)
test=df.day>=21
y=df.grade[test].to_numpy()
r=df['rank'][test].to_numpy()
users=df.user[test].to_numpy()[::10]
ref=ndcg(-r,y)
out=[]
for mode in ['reverse','equal','strong','weak','only']:
    score=r if mode=='reverse' else fit(df,h,~test,test,['self','domain','peer','foreign'],
                                        loss=mode,detail='base',use_rank=False)
    m=ndcg(score,y)
    if mode=='equal':
        equal=m
    control=ref if mode in ['reverse','equal'] else equal
    out.append((mode,'rank' if mode in ['reverse','equal'] else 'equal',np.nanmean(m),
                *clustered(m-control,users)))
pd.DataFrame(out,columns=['mode','reference','ndcg','delta','lo','hi']).to_csv(
    OUT/'no_position.csv',index=False)
