"""Inputs for the controlled Qilin reranking study. All caches stay local."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from features import _candidate_notes, NOTE_COLUMNS, CONTENT_PREFIX_LENGTH
from slates import load_slates_at_depths
from run_engagement import build_rank_features
from position_head import fit_query_frequencies

BASE = Path(os.getenv("QILIN_ROOT") or Path(__file__).resolve().parents[5])
WORK = BASE / "work/qilin_study"
OUT = BASE / "outputs/qilin-study"
DATA = BASE / "work/qilin_data"
LOG = DATA / "train-00000-of-00001.parquet"
IDS = DATA / "search_test_identifiers.json"


def frames():
    return tuple(pd.read_parquet(WORK / f"{side}.parquet") for side in ("train", "val"))


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    data = load_slates_at_depths(LOG, IDS, [10, 30], include_engagement=True)
    train, val = data[30]
    val = val.loc[val.request_key.isin(data[10][1].request_key)].reset_index(drop=True)
    del data
    for side, frame in zip(("train", "val"), (train, val)):
        frame.to_parquet(WORK / f"{side}.parquet", index=False)
        print(side, len(frame), frame.request_key.nunique(), flush=True)
    freq = fit_query_frequencies(LOG, IDS)
    freq.rename_axis("text").rename("freq").to_frame().to_parquet(WORK / "freq.parquet")
    keys = list(set(train.note_id) | set(val.note_id))
    notes = sorted((WORK / "notes").glob("train-*.parquet"))
    rows = ((i, t, (body or "")[:CONTENT_PREFIX_LENGTH], kind)
            for i, t, body, kind in _candidate_notes(notes, keys))
    subset = pd.DataFrame.from_records(rows, columns=NOTE_COLUMNS).drop_duplicates("note_idx")
    subset.to_parquet(WORK / "posts.parquet", index=False)
    print("posts", len(subset), len(keys), flush=True)
    xt, xv, names = build_rank_features(train, val, [WORK / "posts.parquet"])
    np.save(WORK / "xt.npy", xt)
    np.save(WORK / "xv.npy", xv)
    (OUT / "features.json").write_text(json.dumps(names, indent=2))
    print("features", xt.shape, xv.shape)


if __name__ == "__main__":
    prepare()
