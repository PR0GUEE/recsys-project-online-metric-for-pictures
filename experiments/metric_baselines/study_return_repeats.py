"""Paired repeat of the model selected on the late train segment."""
import numpy as np
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS
from study_data import WORK, frames


def main():
    train,_=frames()
    state=np.load(WORK/"history/state.npz")
    matrices=[]
    for side, part in zip(["xt","xv"],["train","val"]):
        s=state[part]
        x=np.load(WORK / f"{side}.npy")
        st=np.load(WORK/"funnel"/f"{side}_static.npy")
        matrices.append(np.column_stack((x,st,(s>0).astype(float),(s==3).astype(float))))
    x,z=matrices
    pred={}
    for seed in [17,91,123,2026]:
        params=dict(CATBOOST_PARAMS,random_seed=seed)
        model=CatBoostRegressor(**params).fit(x, train.click.to_numpy())
        pred[f"post_reaction_{seed}"]=model.predict(z)
        print(seed,flush=True)
    np.savez(WORK / "history/repeats.npz",**pred)


if __name__ == "__main__":
    main()
