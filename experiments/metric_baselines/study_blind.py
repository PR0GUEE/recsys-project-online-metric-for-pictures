"""Generate text-only cards. Never give the key or outcomes to an assessor."""
import argparse
import json
import numpy as np
import pandas as pd
from compare import _rank_candidates, _request_starts
from features import _normalize_text
from study_data import WORK, frames


def excerpts():
    posts = pd.read_parquet(WORK / "posts.parquet").set_index("note_idx")
    def get(i):
        title, body = posts.loc[i, ["note_title", "note_content"]]
        title, body = (" ".join(str(x).split()) if pd.notna(x) else "" for x in (title, body))
        text = title if body in title else title + " " + body.removeprefix(title)
        return text.strip()[:65] or "∅"
    return get


def write_cards(task, rows, rng):
    rng.shuffle(rows)
    blind, key = [], []
    for i, (metadata, text) in enumerate(rows):
        code = f"{task[0]}{i+1:03}"
        key.append(dict(code=code, **metadata))
        if text:
            blind.append(code + " " + text)
    (WORK / f"{task}_cards.txt").write_text("\n".join(blind) + "\n")
    pd.DataFrame(key).to_csv(WORK / f"{task}_key.csv", index=False)
    print(task, len(rows), "to judge", len(blind))


def relevance():
    rng = np.random.default_rng(20261214)
    train, _ = frames()
    train["word"] = train["query"].map(_normalize_text)
    freq = pd.read_parquet(WORK / "freq.parquet").freq
    hi = train.position.between(1, 2)
    lo = train.position.between(6, 10)
    keys = set(train.request_key[hi]) & set(train.request_key[lo])
    groups = train[train.request_key.isin(keys)].groupby("word").request_key.unique()
    frequent = freq.nlargest(20, keep="all").index.intersection(groups.index)
    rare = rng.choice(freq[freq == 1].index.intersection(groups.index), size=len(frequent), replace=False)
    get = excerpts()
    rows = []
    grouped = train.groupby("request_key", sort=False).indices
    for cohort, words in [("head", frequent), ("once", rare)]:
        for word in words:
            ids = grouped[rng.choice(groups.loc[word])]
            a, b = [rng.choice(ids[mask.to_numpy()[ids]]) for mask in (hi, lo)]
            for idx, band in [(a, "high"), (b, "low")]:
                row = train.iloc[idx]
                meta = dict(cohort=cohort, band=band, request=row.request_key, note=row.note_id)
                rows.append((meta, json.dumps([row.query, get(row.note_id)], ensure_ascii=False)))
    write_cards("relevance", rows, rng)


def sbs(scores=None):
    rng = np.random.default_rng(1231214)
    _, val = frames()
    if scores is None:
        scores = {**np.load(WORK / "models.npz"), **np.load(WORK / "expansion.npz")}
    starts = _request_starts(val)
    sizes = np.diff(starts, append=len(val))
    group = np.repeat(np.arange(len(starts)), sizes)
    get = excerpts()
    rows = []
    for study, exp, control in [("H1", "pair_curve", "pair_base"), ("H2", "Y_D", "Y_C")]:
        rankings = []
        for model in [exp, control]:
            order = _rank_candidates(scores[model], group)
            rankings.append([order[i:i+min(5, n)].tolist() for i, n in zip(starts, sizes)])
        diff = [i for i, (a, b) in enumerate(zip(*rankings)) if a != b]
        uniform = rng.choice(len(starts), 50, replace=False)
        remaining = np.setdiff1d(diff, uniform)
        extras = rng.choice(remaining, min(len(remaining), 20), replace=False)
        print(study, "different top 5", len(diff))
        for sample, selected in [("random", uniform), ("changed", extras)]:
            for i in selected:
                left = int(rng.integers(2))
                a, b = rankings[left][i], rankings[1-left][i]
                key = dict(study=study, sample=sample, request=val.request_key.iloc[starts[i]],
                           experiment_side="LR"[left], same=a == b)
                if a == b:
                    rows.append((key, None))
                    continue
                ids = rng.permutation(sorted(set(a+b))).tolist()
                tags = {j: chr(65+k) for k, j in enumerate(ids)}
                pool = {tags[j]: get(val.note_id.iloc[j]) for j in ids}
                text = [val["query"].iloc[starts[i]], "".join(map(tags.get, a)), "".join(map(tags.get, b)), pool]
                rows.append((key, json.dumps(text, ensure_ascii=False)))
    write_cards("sbs", rows, rng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["relevance", "sbs"])
    args = parser.parse_args()
    {"relevance": relevance, "sbs": sbs}[args.task]()
