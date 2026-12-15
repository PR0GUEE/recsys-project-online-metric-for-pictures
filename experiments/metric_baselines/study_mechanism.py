"""Post-hoc check: separate position averages from item-level information in the Y penalty."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS, signal_targets
from study_data import WORK, OUT, frames
from study_eval import score_arrays


def targets(train):
    t = signal_targets(train)
    cost = pd.Series(t["click"] - t["skip_penalty"], index=train.index)
    mean_cost = cost.groupby(train.position).transform("mean").to_numpy()
    return {"average_cost": t["click"] - mean_cost, "centered": t["skip_penalty"] + mean_cost}


def main():
    train, val = frames()
    x, z = [np.load(WORK / f"{side}.npy") for side in ("xt", "xv")]
    t = signal_targets(train)
    labels = targets(train)
    pos = train.assign(skip=t["skip_penalty"] < 0, Y=t["skip_penalty"], **labels)
    table = pos.groupby("position")[["click", "like", "skip", "Y", *labels]].mean()
    table["rows"] = pos.groupby("position").size()
    table.to_csv(OUT / "position_targets.csv")
    extra = {}
    for label, y in labels.items():
        model = CatBoostRegressor(**CATBOOST_PARAMS).fit(x, y)
        extra[label] = model.predict(z)
    for name in ["X", "Y"]:
        target = t["click" if name == "X" else "skip_penalty"]
        for tag, cols in [("only_pos", slice(-1, None)), ("no_pos", slice(None, -1))]:
            model = CatBoostRegressor(**CATBOOST_PARAMS).fit(x[:, cols], target)
            extra[name + "_" + tag] = model.predict(z[:, cols])
    np.savez(WORK / "effects.npz", **extra)
    basic = np.load(WORK / "models.npz")
    preds = {**{k: basic[k] for k in ("X", "Y", "guard", "equal_log", "multi")}, **extra}
    scores, starts, sizes, counts, tops = score_arrays(val, preds)
    rows = []
    for j, name in enumerate(["qilin", *preds]):
        first = tops[:, j, 0]
        changed = first != tops[:, 1, 0]
        better = scores[:, j, 3] > scores[:, 1, 3]
        worse = scores[:, j, 3] < scores[:, 1, 3]
        diff = scores[:, j, 0] - scores[:, 1, 0]
        rows.append(dict(model=name, first_changed_vs_X=int(changed.sum()),
                         gained_hit1=int(better.sum()), lost_hit1=int(worse.sum()),
                         from_pos4=int((val.position.to_numpy()[first] == 4).sum()),
                         from_pos30=int((val.position.to_numpy()[first] == 30).sum()),
                         net_ndcg_top_changed=diff[changed].sum()/len(diff),
                         net_ndcg_top_kept=diff[~changed].sum()/len(diff)))
    pd.DataFrame(rows).to_csv(OUT / "first_place.csv", index=False)


if __name__ == "__main__":
    main()
