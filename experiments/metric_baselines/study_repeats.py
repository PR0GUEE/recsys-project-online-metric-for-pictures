"""Paired seed check for the original click model X and the multi-action ranker."""
import numpy as np
from catboost import CatBoostRegressor

from compare import CATBOOST_PARAMS
from run_engagement import COMPOSITES, composite, signals
from study_data import WORK, frames


def main():
    train, _ = frames()
    x, z = [np.load(WORK / f"{side}.npy") for side in ("xt", "xv")]
    t = signals(train)
    targets = {"X": t["click"], "multi": composite(t, COMPOSITES["strong_actions"])}
    preds = {}
    for seed in [17, 91, 123, 2026]:
        for name, y in targets.items():
            model = CatBoostRegressor(**dict(CATBOOST_PARAMS, random_seed=seed))
            preds[f"{name}_{seed}"] = model.fit(x, y).predict(z)
            print(name, seed, flush=True)
    np.savez(WORK / "repeats.npz", **preds)


if __name__ == "__main__":
    main()
