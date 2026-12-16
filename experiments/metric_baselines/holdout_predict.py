"""Generate predictions without passing current clicks, dwell or likes to a ranker."""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRanker, CatBoostRegressor

from holdout_data import ROOT, WORK, SAFE, CACHE, inputs
from holdout_expansion import expanded_predictions
from holdout_cosine import predict_return
from qilin_rank import score_exceptions
from study_history import prior_state

POINT = ("X", "Y", "guard", "equal_log", "equal_flat", "equal_local", "multi", "likes", "long")
PAIRS = ("pair_base", "pair_curve", "pair_above", "pair_below", "pos_base", "pos_curve")
NEW = ("conf_far", "conf_near", "conf_between")


def frozen(target, train, z, notes):
    scores, models = {}, {}
    for name in (*POINT, *PAIRS, *NEW):
        folder = WORK / "conf" if name in NEW else ROOT / "models"
        model = CatBoostRegressor() if name in POINT else CatBoostRanker()
        model.load_model(str(folder / (name + ".cbm")))
        cols = 16 if name in POINT or name.startswith("pos_") else 15
        if len(model.feature_names_) != cols:
            raise ValueError(f"Unexpected feature count for {name}")
        scores[name] = model.predict(z[:, :cols])
        if name in ("X", "Y"):
            models[name] = model

    params = json.loads((ROOT / "results/sparse_validation.json").read_text())["click"]
    keys = target.note_id.unique()
    parts = []
    for path in notes:
        part = pq.read_table(path, columns=["note_idx", "commercial_flag"]).to_pandas()
        parts.append(part[part.note_idx.isin(keys)])
    flag = pd.concat(parts).drop_duplicates("note_idx").set_index("note_idx").commercial_flag
    marked = flag.loc[target.note_id].to_numpy() != 0
    _, prior = prior_state(train, target)
    rules = score_exceptions(target.position, marked, prior, np.asarray(params["curve"]), params["factors"])
    scores.update({"click_" + k: v for k, v in rules.items()})
    return scores, models


def predict(side):
    train, frame, z, posts, texts, vectors, model_dir = inputs(side)
    target = frame[SAFE]
    notes = sorted((WORK / "notes").glob("train-*.parquet"))
    directory = CACHE / side
    directory.mkdir(exist_ok=True)
    scores, models = frozen(target, train, z, notes)
    print(side, "frozen scores", len(scores), flush=True)
    expanded, bank, audit = expanded_predictions(train, target, z, posts, texts, vectors, models)
    scores.update(expanded)
    print(side, audit, flush=True)
    bank.to_parquet(directory / "sources.parquet")
    (directory / "expansion.json").write_text(json.dumps(audit, indent=2))
    np.savez(directory / "predictions.npz", **scores)


def cosine(side):
    train, frame, z, posts, texts, vectors, model_dir = inputs(side)
    notes = sorted((WORK / "notes").glob("train-*.parquet"))
    value = predict_return(train, frame[SAFE], z, posts, notes, texts, vectors, model_dir, CACHE / side)
    np.save(CACHE / (side + "_cos.npy"), value)
