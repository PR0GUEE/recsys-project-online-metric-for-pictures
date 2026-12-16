"""Rebuild Qilin evaluation slates and freeze the inputs to every ranker."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import (CONTENT_PREFIX_LENGTH, NOTE_COLUMNS, TEXT_FEATURE_NAMES,
                      _candidate_notes, _normalize_text, build_features)
from slates import (_T1, _T2, _DTYPES, _DETAILS, _ENGAGEMENT_DTYPES, _ENGAGEMENT_FIELDS,
                    _TRAIN_COLUMNS, _candidate_rows, _request_timestamps)
from study_data import WORK, LOG, IDS, frames
from expansion_bank import encode_queries

ROOT = Path(__file__).resolve().parents[2]
CACHE = WORK / "holdout"
SAFE = ["request_key", "query", "user_id", "session_id", "request_start", "note_id", "position"]
HASHES = {
    "train": "dbe68affa5ea64aad0744fa9c08ac9d8d58180564ab28c0625684eaa09534bdd",
    "test": "89dd99821e365341860d69f77bab36eeb8d8b692194e082e40a9ea6ea39ff243",
    "notes": ["e8b7454bf71fadc17242c97bf57f2d06e38825344e530f93113942ac3a145efd",
              "b8a673d9968d58028b6c24d39c9e47d00d3a9741daf82557b2314eb1e3149845",
              "2dc71a2b88beb115cf9e55a6f792f0b0d7a54367bd6083c0f41a08087f7bb1dd",
              "6a1a888431f0f749ad29800bdd65c8270f1f14e972589909462e8bd948c1f980",
              "b63ed072194c231005fa6ffcf4e237eb8d127fab71095c735a4cf69849a426b6"],
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official_frame(requests):
    rows = []
    for key, req in enumerate(requests):
        times = _request_timestamps(req)
        if not times or min(times) < _T2:
            continue
        candidates = list(_candidate_rows(req, 30, key, include_engagement=True))
        if candidates and candidates[0][4] <= 10:
            rows.extend(candidates)
    schema = {**_DTYPES, **_ENGAGEMENT_DTYPES}
    return pd.DataFrame(rows, columns=list(schema)).astype(schema)


def check_splits(train, val, test):
    if not (train.request_end.max() < _T1 <= val.request_start.min()
            and val.request_end.max() < _T2 <= test.request_start.min()):
        raise ValueError("Overlapping periods or empty evaluation set")
    sessions = [set(zip(f.user_id, f.session_id)) for f in (train, val, test)]
    if any(sessions[a] & sessions[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Shared user/session across splits")
    for f in (train, val, test):
        if not f.request_key.is_monotonic_increasing or f.duplicated(["request_key", "note_id"]).any():
            raise ValueError("Non-contiguous requests or duplicate posts")


def test_inputs(target, notes, path):
    keys = list(target.note_id.unique())
    rows = ((i, title, (text or "")[:CONTENT_PREFIX_LENGTH], kind)
            for i, title, text, kind in _candidate_notes(notes, keys))
    posts = pd.DataFrame.from_records(rows, columns=NOTE_COLUMNS).drop_duplicates("note_idx")
    if len(posts) != len(keys):
        raise ValueError("Missing candidate posts")
    posts.to_parquet(path, index=False)
    _, z, names = build_features(target.iloc[:0], target, [path])
    if names != list(TEXT_FEATURE_NAMES):
        raise ValueError("Expected floating-point post type in the pinned Qilin snapshot")
    types = posts.set_index("note_idx").note_type.reindex(target.note_id).to_numpy()
    # Frozen categories and order from train, never inferred from test frequencies.
    z = np.column_stack((z, types == 1, types == 2, target.position)).astype(np.float32)
    return z


def prepare(test_path, model_dir):
    CACHE.mkdir(exist_ok=True, parents=True)
    notes = sorted((WORK / "notes").glob("train-*.parquet"))
    if dict(train=digest(LOG), test=digest(test_path), notes=list(map(digest, notes))) != HASHES:
        raise ValueError("Expected the seven original parquet files from 2d79000")
    train, val = frames()
    ids = json.loads(IDS.read_text())["rows"]
    p = pq.ParquetFile(test_path)
    if ids != p.read(columns=["search_idx", "user_idx", "session_idx"]).to_pylist():
        raise ValueError("The test identifiers used to split train are inconsistent")
    names = [*TEXT_FEATURE_NAMES, "note_type=1.0", "note_type=2.0", "original_qilin_position"]
    if json.loads((ROOT / "results/features.json").read_text()) != names:
        raise ValueError("Incompatible input features")
    columns = [*_TRAIN_COLUMNS, *(f"{_DETAILS}.list.element.{c}" for c in _ENGAGEMENT_FIELDS)]
    test = official_frame(p.read(columns=columns).to_pylist())
    check_splits(train, val, test)
    if len(train) != 394139 or len(val) != 91011 or len(test) != 91107:
        raise ValueError("Unexpected row count for the pinned temporal split")
    print("official raw / kept / rows", p.metadata.num_rows, test.request_key.nunique(), len(test))
    z = test_inputs(test[SAFE], notes, CACHE / "posts.parquet")
    np.save(CACHE / "x_test.npy", z)
    test.to_parquet(CACHE / "test.parquet", index=False)
    # Each phrase is embedded independently. Only training phrases enter the search index.
    keys = set(_normalize_text(q) for q in p.read(columns=["query"])["query"].to_pylist())
    for f in (train, val):
        keys.update(f["query"].map(_normalize_text))
    (WORK / "bank").mkdir(exist_ok=True)
    encode_queries(sorted(keys), model_dir, WORK / "bank")
    print("Inputs ready", z.shape, len(keys), flush=True)


def inputs(side):
    train, val = frames()
    test = pd.read_parquet(CACHE / "test.parquet")
    check_splits(train, val, test)
    target, x_path, posts = ((test, CACHE / "x_test.npy", CACHE / "posts.parquet") if side == "test"
                             else (val, WORK / "xv.npy", WORK / "posts.parquet"))
    z = np.load(x_path)
    if z.shape != (len(target), 16) or not np.array_equal(z[:, -1], target.position):
        raise ValueError("Incorrect feature order")
    with np.load(WORK / "bank/queries.npz", allow_pickle=False) as data:
        texts, vectors, model_dir = data["texts"], data["vectors"], Path(data["model"].item())
    return train, target, z, posts, texts, vectors, model_dir
