"""Rerank Qilin candidates with strictly earlier train sessions of the same user.

Run after study_data and study_train. No validation feedback enters history.
Session end is the last logged search timestamp, not a feedback ingestion time.
"""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from compare import CATBOOST_PARAMS, _cluster_bootstrap, _validation_ndcg
from run_engagement import COMPOSITES, composite, signals, split_calibration
from study_data import OUT, WORK, frames
from study_outcomes import METRICS, contrast, outcomes

CACHE = WORK / "personal"
RESULT = OUT / "personal"
TOPICS = ["taxonomy1_id", "taxonomy2_id", "taxonomy3_id"]
CONTROLS = ("X", "multi")


def metadata():
    cols = ["note_idx", "note_type", "image_num", "video_duration", *TOPICS]
    files = sorted((WORK / "notes").glob("train-*.parquet"))
    posts = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    posts = posts.drop_duplicates("note_idx").set_index("note_idx")
    posts[TOPICS] = posts[TOPICS].replace(["nan", "", "None"], np.nan)
    # Match the format as well as coarse within-format length.
    posts["size"] = np.select(
        [posts.note_type == 1, posts.note_type == 2],
        [np.searchsorted([1, 4, 9], posts.image_num),
         4 + np.searchsorted([15, 60, 180], posts.video_duration)],
        default=np.nan,
    )
    return posts


def history(train, target, posts):
    """Emit train and target rows in input order. Targets can omit all responses."""
    columns = ["user_id", "session_id", "request_start", "position", "note_id", "query"]
    rows = pd.concat([train[columns], target[columns]], ignore_index=True)
    sessions = ["user_id", "session_id"]
    start = rows.groupby(sessions, dropna=False).request_start.transform("min")
    end = train.groupby(sessions, dropna=False).request_end.transform("max")
    media = posts.reindex(rows.note_id).reset_index(drop=True)
    facts = pd.DataFrame({
        "shows": 1, "clicks": train.click.to_numpy(),
        "long": ((train.click > 0) & (train.page_time >= 10)).astype(int).to_numpy(),
        "likes": train.like.to_numpy(), "saves": train.collect.to_numpy(),
    })
    users = rows.user_id.to_numpy()
    source = pd.DataFrame({"time": end.to_numpy(), "uid": users[:len(train)]})
    target_rows = pd.DataFrame({"time": start.to_numpy(), "uid": users, "row": np.arange(len(rows))})
    src = source.sort_values("time", kind="stable")
    dst = target_rows.sort_values("time", kind="stable")

    def prior(values, matched=None):
        # Cumulative train-only sums, then a strict backward join at session start.
        left, right = dst.copy(), src.copy()
        keys = ["uid"]
        if matched is not None:
            code = pd.factorize(matched)[0]
            right["key"] = code[right.index]
            right = right[right.key >= 0]
            left["key"] = code[left.index]
            keys.append("key")
        right["last"] = right.time
        right[values.columns] = values.loc[right.index].groupby(
            [right[k] for k in keys], sort=False
        ).cumsum()
        sums = pd.merge_asof(left, right, on="time", by=keys, allow_exact_matches=False)
        sums["age"] = sums.time - sums["last"]
        return sums.set_index("row")[[*values.columns, "age"]].reindex(rows.index).fillna(0)

    note = prior(facts, rows.note_id)
    user = prior(facts.assign(
        requests=(~train.request_key.duplicated()).to_numpy(dtype=int),
        click_position=(train.position * train.click).to_numpy(),
        first_clicks=((train.position == 1) & (train.click > 0)).to_numpy(dtype=int),
    ))
    features = {f"post_{k}": note[k] for k in note}
    for key in ["requests", "shows", "clicks", "age"]:
        features["user_" + key] = user[key]
    features["user_ctr"] = user.clicks / user.shows.clip(lower=1)
    for act in ["long", "likes", "saves", "click_position", "first_clicks"]:
        features["user_" + act + "_per_click"] = user[act] / user.clicks.clip(lower=1)
    query = prior(facts[["shows", "clicks"]], rows["query"])
    features["query_shows"] = query.shows
    features["query_clicks"] = query.clicks

    groups = {"format": media.note_type, "size": media["size"],
              **{f"topic{i}": media[k] for i, k in enumerate(TOPICS, 1)}}
    for tag, key in groups.items():
        past = prior(facts, key)
        features[tag + "_shows"] = past.shows
        features[tag + "_age"] = past.age
        for act in ["clicks", "long", "likes", "saves"]:
            # Residual reaction rate relative to this user's history. A matching
            # topic never seen before gets zero, with exposure count separate.
            expected = past.shows * user[act] / user.shows.clip(lower=1)
            features[tag + "_" + act + "_lift"] = (past[act] - expected) / (past.shows + 5)
    x = np.column_stack(list(features.values())).astype(np.float32)
    return x[:len(train)], x[len(train):], list(features)


def predict(train, x, z, a, b, names, baseline=None):
    labels = signals(train)
    ys = {"X": labels["click"], "multi": composite(labels, COMPOSITES["strong_actions"])}
    preds = {} if baseline is None else dict(baseline)
    warm = b[:, names.index("user_shows")] > 0
    steps = {"base": 0, "repeat": names.index("user_requests"),
             "habits": names.index("format_shows"), "personal": len(names)}
    for step, stop in steps.items():
        if step == "base" and baseline is not None:
            continue
        fit_x = np.column_stack((x, a[:, :stop]))
        test_x = np.column_stack((z, b[:, :stop]))
        for target, y in ys.items():
            name = target if stop == 0 else f"{step}_{target}"
            model = CatBoostRegressor(**CATBOOST_PARAMS).fit(fit_x, y)
            preds[name] = model.predict(test_x)
            if stop:
                preds[name + "_warm"] = np.where(warm, preds[name], preds[target])
            print("Fitted", name, flush=True)
        if stop:
            # Convert outputs to comparable units using only training means.
            preds[step + "_blend"] = sum(preds[step + "_" + k + "_warm"] / y.mean()
                                         for k, y in ys.items()) / len(ys)
    return preds


def evaluate(frame, pred, history_x, names, split):
    scores, counts, starts = _validation_ndcg(frame, pred.values(), labels=outcomes(frame))
    models = ["qilin", *pred]
    users = frame.user_id.to_numpy()[starts]
    warm = history_x[starts, names.index("user_shows")] > 0
    seen = np.logical_or.reduceat(history_x[:, names.index("post_shows")] > 0, starts)
    slices = {"all": np.ones(len(starts), bool), "cold": ~warm, "warm": warm,
              "repeated_post": seen, "warm_no_repeat": warm & ~seen}
    rows = []
    for cohort, mask in slices.items():
        for model, means in zip(models, scores[mask].mean(axis=0)):
            rows.append(dict(cohort=cohort, model=model, requests=int(mask.sum()),
                             users=len(np.unique(users[mask])), **dict(zip(METRICS, means))))
    df = pd.DataFrame(rows)
    df.to_csv(RESULT / (split + ".csv"), index=False)
    all_scores = df[df.cohort == "all"].set_index("model")[list(METRICS)]
    print(all_scores.round(6).to_string(), flush=True)
    if split == "development":
        return (all_scores / all_scores.loc["multi"]).mean(axis=1).idxmax()
    boot = _cluster_bootstrap(scores, np.ones_like(counts), users)
    pairs = [(m, ref) for m in pred if m not in CONTROLS for ref in CONTROLS]
    pd.DataFrame(contrast(models, scores, boot, pairs)).to_csv(RESULT / "deltas.csv", index=False)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    train, val = frames()
    x, z = [np.load(WORK / f"{side}.npy") for side in ("xt", "xv")]
    posts = metadata()
    early, late, cutoff = split_calibration(train)
    # X is row-local except for the two dummy columns; both types occur in early.
    a, b, names = history(early, late, posts)
    dev = predict(early, x[train.request_key.isin(early.request_key)],
                  x[train.request_key.isin(late.request_key)], a, b, names)
    choice = evaluate(late, dev, b, names, "development")
    print("Selected on development", choice, flush=True)
    a, b, names = history(train, val, posts)
    np.save(CACHE / "xt_personal.npy", a)
    np.save(CACHE / "xv_personal.npy", b)
    (CACHE / "features.json").write_text(json.dumps(names, indent=2))
    with np.load(WORK / "models.npz") as cached:
        controls = {k: cached[k] for k in CONTROLS}
    pred = predict(train, x, z, a, b, names, controls)
    np.savez(CACHE / "preds.npz", **{k: p for k, p in pred.items() if k not in CONTROLS})
    evaluate(val, pred, b, names, "validation")
    summary = dict(chosen=choice, rule="mean ratio across three NDCG@10 scores relative to multi",
                   inner_cutoff=cutoff, early_requests=early.request_key.nunique(),
                   late_requests=late.request_key.nunique(), features=names, params=CATBOOST_PARAMS,
                   positive_history_rows=int((b[:, names.index("user_shows")] > 0).sum()),
                   repeated_rows=int((b[:, names.index("post_shows")] > 0).sum()),
                   previously_clicked_rows=int((b[:, names.index("post_clicks")] > 0).sum()),
                   packages={k: version(k) for k in ["catboost", "numpy", "pandas", "pyarrow"]},
                   python=platform.python_version(), machine=platform.machine(),
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           [Path(__file__), WORK / "train.parquet", WORK / "val.parquet",
                            CACHE / "preds.npz", CACHE / "xt_personal.npy", CACHE / "xv_personal.npy"]})
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
