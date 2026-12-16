"""Hold distance fixed and remove dependence of pair weights on winner direction."""
from experiment import OUT, Path, read, history, np, pd, sys, ndcg, clustered, fit

df=read(Path(sys.argv[1]))
h=history(df,28)
table=pd.read_csv(OUT.parent/'adserp/pairs.csv')
read_table=table[(table.layout=='gap')&(table.scope=='all')&(table.outcome=='read')]
direct=read_table.set_index('d').loc[[1,2,3,4,5],['above','below']].to_numpy()
a,b=direct.T
weights={'flat':np.ones_like(direct),'read':direct}
for name,x in [('arithmetic',(a+b)/2),('min',np.minimum(a,b)),('harmonic',2*a*b/(a+b))]:
    weights[name]=np.column_stack([x,x])

rows=[]
for split,last,end in [('test',20,27),('validation',15,20)]:
    train=df.day<=last
    pred=df.day.between(last+1,end)
    users=df.user[pred].to_numpy()[::10]
    y=df.grade[pred].to_numpy()
    clicks=df.click[train].to_numpy().reshape(-1,10)
    _,winner,loser=np.where((clicks[:,:,None]==1)&(clicks[:,None,:]==0))
    upper=winner<loser
    gap=np.minimum(np.abs(winner-loser),5)-1
    scores={}
    for name,w in weights.items():
        # A winner on top implies the skipped result is below, i.e. column 1.
        mass=w[gap,upper.astype(int)]
        mass=mass/mass.mean()
        share=mass[upper].sum()/mass.sum()
        print(split,name,'upper, lower, share',upper.sum(),(~upper).sum(),share,flush=True)
        s=fit(df,h,train,pred,['self','domain','peer','foreign'],
              loss='equal',detail='base',weights=w)
        scores[name]=ndcg(s,y)
        print(split,name,'ndcg',np.nanmean(scores[name]),flush=True)
        rows.append([split,name,int(upper.sum()),int((~upper).sum()),share,
                     int(np.isfinite(scores[name]).sum()),np.nanmean(scores[name])])
    for row in rows:
        if row[0]==split:
            for ref in ['flat','read']:
                row.extend(clustered(scores[row[1]]-scores[ref],users))
    pd.DataFrame(rows,columns=['split','weights','upper_wins','lower_wins','upper_mass_share',
        'positive','ndcg','delta_flat','lo_flat','hi_flat','delta_read','lo_read','hi_read']).to_csv(
        OUT/'symmetric.csv',index=False)
