"""Stability of the cosine model retained by the development comparison."""
import numpy as np
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS
from study_data import WORK, frames
from study_joint import assemble


def main():
    train,_ = frames()
    state = np.load(WORK/"history/state.npz")
    x = assemble("xt",state["train"],slice(None))[:, :-5]
    z = assemble("xv",state["val"],slice(None))[:, :-5]
    pred = {}
    for seed in [17,91,123,2026]:
        params = dict(CATBOOST_PARAMS,random_seed=seed)
        model = CatBoostRegressor(**params).fit(x, train.click.to_numpy())
        model.save_model(str(WORK / f"return_cosine_{seed}.cbm"))
        pred[f"return_cosine_{seed}"] = model.predict(z)
        print(seed,flush=True)
    np.savez(WORK / "history/cosine_repeats.npz",**pred)


if __name__ == "__main__":
    main()
