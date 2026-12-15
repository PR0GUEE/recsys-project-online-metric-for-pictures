"""Audit query drift on a simple random sample of covered requests."""
import sys
import json
import numpy as np
import pandas as pd
from study_data import WORK, OUT


def cards():
    bank = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False)
    sample = bank.loc[bank.covered].sample(n=50, random_state=1712)
    rng = np.random.default_rng(202612)
    items = []
    for i, t in enumerate(sample.itertuples(), 1):
        a, b = t.semantic_source, t.feedback_source
        flip = int(rng.integers(2))
        if flip:
            a, b = b, a
        items.append(dict(case=i, first="D" if flip else "C", same=a == b))
        print(i, json.dumps([t.original, a, b], ensure_ascii=False))
    pd.DataFrame(items).to_csv(WORK / "intent_key.csv", index=False)


def decode():
    raw = pd.read_csv(WORK / "intent.csv", dtype=str)
    key = pd.read_csv(WORK / "intent_key.csv", dtype=str)
    group = key.merge(raw, on="case")
    for arm in "CD":
        group[arm] = np.where(group["first"] == arm, group["left"], group["right"])
    group[["case", "same", "C", "D"]].to_csv(OUT / "intent.csv", index=False)
    print(pd.crosstab(group.C, group.D, margins=True))
    print("disagreement on duplicate phrasing", ((group.same == "True") & (group.C != group.D)).sum())


if __name__ == "__main__":
    {"cards": cards, "decode": decode}[sys.argv[1]]()
