"""One-signal-at-a-time reranking on top of a validation-selected personal boost."""
from experiment import OUT, Path, read, history, np, pd, sys, ndcg, clustered

def compare(df, cutoff):
    # Estimate historical expected clicks per shown position using strictly earlier days.
    # Carry expected clicks along with actual clicks in the same aggregation.
    byrank=df.groupby(['day','rank']).click.agg(['size','sum'])
    prev=byrank.groupby(level=1).cumsum()-byrank
    expected=(prev['sum']/prev['size'].replace(0,np.nan)).fillna(0.)
    # First day has no prior, so exclude it from residuals.
    d=df.copy()
    d['residual']=(d.click-d.join(expected.rename('e'),on=['day','rank']).e)*(d.day>1)
    h=history(d,cutoff)
    rank=-np.log2(1+df['rank'].to_numpy())
    valid=df.day.between(16,20).to_numpy()
    test=(df.day>=21).to_numpy()
    y=df.grade.to_numpy()
    user=df.user.to_numpy()[test][::10]
    def val(scores):
        return np.nanmean(ndcg(scores[valid],y[valid]))
    boosts=[.5,1,2,4,8]
    quality=h['self'].quality.to_numpy()
    boost=max(boosts,key=lambda b: val(rank+b*quality))
    base=rank+boost*quality
    ref=ndcg(base[test],y[test])
    out=[]
    for src in h:
        for col in ['quality','residual','above','below']:
            x=(h[src]['residual']/(h[src].views+1) if col=='residual' else
               h[src].quality if col=='quality' else
               h[src][col]/(h[src].views+1)).to_numpy()
            if col=='quality' and src=='self':
                continue
            weights=[0,.125,-.125,.25,-.25,.5,-.5,1,-1,2,-2,4,-4]
            grid=[val(base+w*x) for w in weights]
            best=weights[int(np.argmax(grid))]
            candidate=ndcg((base+best*x)[test],y[test])
            active=np.isfinite(ref)&(np.ptp(x[test].reshape(-1,10),axis=1)>0)
            out.append((cutoff,src,col,boost,best,max(grid),grid[0],np.nanmean(ref),
                        np.nanmean(candidate),*clustered(candidate-ref,user),active.sum(),
                        *clustered((candidate-ref)[active],user[active])))
    return out

if __name__=='__main__':
    df=read(Path(sys.argv[1]))
    rows=compare(df,28)+compare(df,21)
    pd.DataFrame(rows,columns=['cutoff','source','signal','anchor_boost','weight','val',
        'val_ref','ref','score','delta','lo','hi','active','active_delta','active_lo',
        'active_hi']).to_csv(OUT/'transfer.csv',index=False)
