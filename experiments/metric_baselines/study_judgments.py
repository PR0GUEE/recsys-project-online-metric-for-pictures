"""Decode two isolated AI assessments. Exclude texts and source identifiers from results."""
import numpy as np
import pandas as pd
from study_data import WORK, OUT


def read(task):
    key = pd.read_csv(WORK / f"{task}_key.csv").set_index("code")
    for rater in "ab":
        ratings = pd.read_csv(WORK / f"{task}_{rater}.csv", dtype=str).set_index("code").rating
        key[rater] = ratings
    return key


def relevance():
    df = read("relevance")
    df["case"] = pd.factorize(df.request)[0] + 1
    df[["cohort", "case", "band", "a", "b"]].to_csv(OUT / "blind_relevance.csv")
    print("Agreement", df.a.eq(df.b).sum(), "/", len(df))
    rows = []
    rng = np.random.default_rng(202612)
    for cohort, block in df.groupby("cohort"):
        for rater in ["a", "b", "both"]:
            ratings = block[["a", "b"] if rater == "both" else [rater]].apply(pd.to_numeric, errors="coerce")
            values = block.assign(value=ratings.mean(axis=1, skipna=False))
            pairs = values.pivot(index="case", columns="band", values="value").dropna()
            delta = pairs.high - pairs.low
            draws = rng.choice(delta.to_numpy(), size=(10000, len(pairs))).mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            rows.append(dict(cohort=cohort, rater=rater, total=len(block)//2, scored=len(pairs),
                             high=pairs.high.mean(), low=pairs.low.mean(), difference=delta.mean(),
                             better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                             equal=int((delta == 0).sum()), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "relevance.csv", index=False)


def sbs():
    df = read("sbs")
    for rater in "ab":
        df.loc[df.same, rater] = "T"
        picked = df[rater].isin(["L", "R"])
        df.loc[picked, rater] = np.where(df.loc[picked, rater] == df.loc[picked, "experiment_side"],
                                         "exp", "base")
    df[["study", "sample", "same", "a", "b"]].to_csv(OUT / "blind_sbs.csv")
    rows = []
    for (study, sample), block in df.groupby(["study", "sample"]):
        agree = block.a.eq(block.b)
        row = dict(study=study, sample=sample, total=len(block), same=int(block.same.sum()),
                   different=int((~block.same).sum()), agreed_when_different=int((agree & ~block.same).sum()))
        for rater in ["a", "b", "both"]:
            votes = block.a[agree] if rater == "both" else block[rater]
            for answer in ["exp", "base", "T", "?"]:
                row[rater + "_" + answer] = int(votes.eq(answer).sum())
        row["disagreement"] = int((~agree).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "sbs.csv", index=False)


if __name__ == "__main__":
    relevance()
    sbs()
