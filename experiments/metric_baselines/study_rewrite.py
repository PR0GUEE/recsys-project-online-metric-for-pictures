"""Small model-assisted paraphrase pilot. The author of the phrases sees no outcomes."""
import argparse
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import _request_starts, _validation_ndcg, _rank_candidates
from study_data import WORK, OUT
from study_expansion import expansion_features


def cards():
    banks = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False, dtype={"original": str})
    sample = banks[banks.covered].sample(n=128, random_state=121401)
    items = []
    for arm, column in [("B", None), ("C", "semantic_source"), ("D", "feedback_source")]:
        for row in sample.itertuples():
            items.append((row.request_key, arm, row.original, getattr(row, column) if column else ""))
    key = pd.DataFrame(items, columns=["request_key", "arm", "query", "hint"])
    prompts = key[["query", "hint"]].drop_duplicates().sample(frac=1, random_state=121402)
    prompts["code"] = [f"p{i:03}" for i in range(len(prompts))]
    key.merge(prompts, on=["query", "hint"]).to_csv(WORK / "rewrite_key.csv", index=False)
    lines = [r.code + " " + json.dumps([r.query, r.hint], ensure_ascii=False) for r in prompts.itertuples()]
    (WORK / "rewrite_cards.txt").write_text("\n".join(lines) + "\n")
    print(len(lines))


def evaluate():
    labels = pd.read_csv(WORK / "rewrite_key.csv", keep_default_na=False)
    phrases = pd.read_csv(WORK / "rewrite.tsv", sep="\t", keep_default_na=False, dtype=str, quoting=3)
    labels = labels.merge(phrases, how="left", on="code")
    labels["expanded"] = (labels["query"] + " " + labels.phrase.replace("-", "")).str.strip()
    subset = labels.pivot(index="request_key", columns="arm", values="expanded")
    bank = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False).set_index("request_key").loc[subset.index]
    bank[["semantic", "shown", "feedback", "shuffled"]] = subset[["C", "B", "D", "B"]].values
    val = pd.read_parquet(WORK / "val.parquet")
    keep = val.request_key.isin(bank.index)
    val = val.loc[keep].reset_index(drop=True)
    x = np.load(WORK / "xv.npy")[keep]
    xm, _ = expansion_features(val, bank.reset_index(), x, WORK / "posts.parquet")
    model = CatBoostRegressor().load_model(str(WORK / "Y.cbm"))
    pred = {label: model.predict(xm[key]) for label, key in zip("ABCD", "ASCD")}
    for label in "CD":
        pred[label + "_direct"] = np.load(WORK / "expansion.npz")["Y_" + label][keep]
    scores, counts, starts = _validation_ndcg(val, pred.values(), labels=val[["like"]].to_numpy(bool))
    sizes = np.diff(starts, append=len(val))
    group = np.repeat(np.arange(len(starts)), sizes)
    rows, ranks = [], []
    for i, (name, p) in enumerate(pred.items(), 1):
        order = _rank_candidates(p, group)
        hit = val.like.to_numpy()[order].astype(bool)
        for case, (start, size) in enumerate(zip(starts, sizes), 1):
            liked = np.flatnonzero(hit[start:start+size]) + 1
            ranks.append(dict(arm=name, case=case, size=size, liked_ranks=" ".join(map(str, liked))))
        row = dict(arm=name, requests=len(starts), with_like=int((counts > 0).sum()),
                   ndcg=scores[:, i, 0].mean(), improved=int((scores[:, i, 0] > scores[:, 1, 0]).sum()),
                   worse=int((scores[:, i, 0] < scores[:, 1, 0]).sum()))
        for k in [1, 3, 5]:
            row[f"hit{k}"] = int(np.logical_or.reduceat(hit & (np.arange(len(val))-starts[group] < k), starts).sum())
        rows.append(row)
    pd.DataFrame(ranks).to_csv(OUT / "rewrite_ranks.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "rewrite_pilot.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=["cards", "evaluate"])
    {"cards": cards, "evaluate": evaluate}[cli.parse_args().task]()
