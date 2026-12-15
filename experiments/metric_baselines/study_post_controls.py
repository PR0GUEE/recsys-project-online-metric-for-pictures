"""Paired seed repeats, leave-one-group-out checks and a lighter representation of a post."""
import numpy as np
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS
from study_data import WORK, frames


def main():
    train,_=frames()
    xs=[]
    for side in ["xt","xv"]:
        x=np.load(WORK / f"{side}.npy")
        st=np.load(WORK/"funnel"/f"{side}_static.npy")
        xs.append(np.column_stack((x,st)))
    x,z=xs
    p=np.arange(x.shape[1])-16
    keep={
        "no_topics":p<17,
        "no_style":(p<7)|(p>=17),
        "no_media":(p<0)|(p>=7),
        "format_only":p<7,
        "no_commercial":p!=1
    }
    out={}
    def train_on(seed, subset):
        params=dict(CATBOOST_PARAMS,random_seed=seed)
        model = CatBoostRegressor(**params).fit(x[:,subset],train.click.to_numpy())
        if seed != 42:
            model.save_model(str(WORK / f"post_{seed}.cbm"))
        return model.predict(z[:,subset])
    for seed in [17,91,123,2026]:
        out[f"post_{seed}"]=train_on(seed,slice(None))
        print(seed,flush=True)
    for name, mask in keep.items():
        out[name]=train_on(42,mask)
        print(name,flush=True)
    np.savez(WORK / "funnel/controls.npz",**out)


if __name__ == "__main__":
    main()
