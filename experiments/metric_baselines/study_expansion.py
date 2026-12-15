"""Score H2 query expansions with both frozen models on identical candidate rows."""

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor

from features import build_features, TEXT_FEATURE_NAMES
from study_data import WORK


TEXTS = {"A": "original", "C": "semantic", "S": "shown", "D": "feedback", "R": "shuffled"}


def expansion_features(val, bank, original, posts):
    """Reuse the baseline text transform and preserve fitted note types and position."""
    queries = bank.set_index("request_key").reindex(val.request_key)
    variants = pd.concat(
        [val[["note_id"]].assign(query=queries[column].to_numpy()) for column in TEXTS.values()],
        ignore_index=True,
    )
    # Type categories are already fitted on train. Only take text columns from this pass.
    _, combined, _ = build_features(variants.iloc[:0], variants, [posts])
    n_text = len(TEXT_FEATURE_NAMES)
    matrices = {}
    for key, block in zip(TEXTS, np.split(combined, len(TEXTS))):
        matrices[key] = original.copy()
        matrices[key][:, :n_text] = block[:, :n_text]
    return matrices, queries.covered.to_numpy(dtype=bool)


def score_variants(matrices, covered, original, models):
    scores = {}
    for name, (model, columns) in models.items():
        pred = {key: model.predict(x[:, columns]) for key, x in matrices.items()}
        reference = model.predict(original[:, columns])
        print(name, "A max absolute score difference", np.max(np.abs(pred["A"] - reference)))
        # Every candidate of a request uses the same fallback. CatBoost scores each row separately.
        pred["Smatched"] = np.where(covered, pred["S"], pred["C"])
        pred["Donly"] = np.where(covered, pred["D"], pred["A"])
        scores.update({f"{name}_{key}": values for key, values in pred.items() if key != "A"})
    return scores


def main():
    val = pd.read_parquet(WORK / "val.parquet", columns=["request_key", "note_id"])
    bank = pd.read_csv(WORK / "bank" / "bank.csv", keep_default_na=False)
    original = np.load(WORK / "xv.npy")
    matrices, covered = expansion_features(val, bank, original, WORK / "posts.parquet")
    print("A feature mismatches", np.count_nonzero(matrices["A"] != original), flush=True)
    models = {
        "Y": (CatBoostRegressor().load_model(str(WORK / "Y.cbm")), slice(None)),
        "pair_base": (CatBoostRanker().load_model(str(WORK / "pair_base.cbm")), slice(None, -1)),
    }
    scores = score_variants(matrices, covered, original, models)
    np.savez(WORK / "expansion.npz", **scores)


if __name__ == "__main__":
    main()
