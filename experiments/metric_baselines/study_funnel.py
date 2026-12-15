"""Separate attraction from appreciation, with controls on the original Qilin split."""
import json
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, CatBoostRegressor
from compare import CATBOOST_PARAMS, _request_starts, _validation_ndcg
from run_engagement import split_calibration, composite, COMPOSITES, signals
from study_data import WORK, OUT, frames
from study_outcomes import outcomes, METRICS

FOLDER = WORK / "funnel"


def static_features(t, v):
    fields = ["note_idx", "content_length", "commercial_flag", "image_num", "video_duration",
              "video_height", "video_width", "taxonomy1_id", "taxonomy2_id", "taxonomy3_id"]
    keys = np.concatenate((t.note_id.to_numpy(), v.note_id.to_numpy()))
    idx = pd.Index(np.unique(keys))
    parts = []
    for path in sorted((WORK / "notes").glob("train-*.parquet")):
        data = pq.read_table(path, columns=fields).to_pandas()
        parts.append(data[data.note_idx.isin(idx)])
    info = pd.concat(parts).drop_duplicates("note_idx").set_index("note_idx").reindex(keys)
    texts = pd.read_parquet(WORK / "posts.parquet").set_index("note_idx").reindex(keys)
    features = info[fields[1:7]].copy().reset_index(drop=True)
    features["aspect"] = features.video_height / features.video_width.clip(lower=1)
    title = texts.note_title.fillna("").reset_index(drop=True)
    body = texts.note_content.fillna("").reset_index(drop=True)
    for name, expr in [("questions", r"[？?]"), ("emphatic", r"[！!]"),
                       ("numbers", r"[0-9]+"), ("tags", "#"), ("emoji", r"[\U0001f300-\U0001faff]")]:
        features["title_"+name] = title.str.count(expr)
        features["body_"+name] = body.str.count(expr)
    train_topics = info.taxonomy1_id.iloc[:len(t)].dropna().unique()
    genre = pd.get_dummies(pd.Categorical(info.taxonomy1_id, categories=train_topics), prefix="topic")
    features = pd.concat([features, genre], axis=1)
    out = features.to_numpy(dtype=np.float32)
    np.save(FOLDER/"xt_static.npy", out[:len(t)])
    np.save(FOLDER/"xv_static.npy", out[len(t):])
    (FOLDER/"static.json").write_text(json.dumps(list(features)))
    return out[:len(t)], out[len(t):]


def gain(frame):
    # The ideal DCG belongs to the training target only, never to the features.
    y = frame.like.to_numpy(dtype=float)
    starts = _request_starts(frame)
    k = np.add.reduceat(y, starts).astype(int).clip(max=10)
    norm = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()][k]
    return y / np.repeat(np.where(k > 0, norm, 1), np.diff(starts, append=len(y)))


def classify(x, y, z):
    p = dict(CATBOOST_PARAMS, loss_function="Logloss")
    return CatBoostClassifier(**p).fit(x,y).predict_proba(z)[:,1]


def fit(t, zt, zv, st, sv, base=None):
    logged = signals(t)
    y = t.like.to_numpy()
    opened = (t.click.to_numpy() + y > 0)
    x = np.column_stack((zt, st))
    z = np.column_stack((zv, sv))
    g = gain(t)
    preds = {} if base is None else dict(base)
    if base is None:
        for name, target in [("X", logged["click"]), ("multi", composite(logged, COMPOSITES["strong_actions"])),
                             ("likes", y)]:
            preds[name] = CatBoostRegressor(**CATBOOST_PARAMS).fit(zt,target).predict(zv)
    def save(name, scores):
        preds[name] = scores
        return scores

    save("content_click", CatBoostRegressor(**CATBOOST_PARAMS).fit(x, logged["click"]).predict(z))
    save("content_like", classify(x,y,z))
    p = dict(CATBOOST_PARAMS, loss_function="Poisson")
    save("gain_like", CatBoostRegressor(**p).fit(x, g).predict(z, prediction_type="Exponent"))
    for tag, a, b in [("plain",zt,zv), ("content",x,z)]:
        interest = save("interest_"+tag, classify(a,opened,b))
        conversion = classify(a[opened],y[opened],b)
        save("funnel_"+tag, interest*conversion)
        if tag == "content":
            save("funnel_gain", interest * CatBoostRegressor(**p).fit(
                a[opened], g[opened]).predict(b, prediction_type="Exponent"))
            # Same-request active negatives. No user with zero likes becomes a negative user.
            rival = opened & t.groupby("request_key").like.transform("sum").gt(0).to_numpy()
            save("same_request", interest*classify(a[rival], y[rival], b))
            save("conversion_only", conversion)
    return preds


def evaluate(v, pred, name):
    scores, counts, _ = _validation_ndcg(v, pred.values(), labels=outcomes(v))
    result = pd.DataFrame(scores.mean(axis=0), index=["qilin", *pred], columns=METRICS)
    result.index.name="model"
    result.to_csv(OUT / ("funnel_" + name + ".csv"))
    print(name,len(counts),result.round(6).to_string(),flush=True)


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    t,v=frames()
    st, sv = static_features(t,v)
    xt, xv=[np.load(WORK / f"{n}.npy") for n in ("xt","xv")]
    early, late, cut = split_calibration(t)
    first, last = (t.request_key.isin(s.request_key).to_numpy() for s in (early, late))
    fit_inner = fit(early,xt[first],xt[last],st[first],st[last])
    evaluate(late,fit_inner,"inner")
    np.savez(FOLDER/"inner.npz",**fit_inner)
    ref = np.load(WORK/"models.npz")
    full = fit(t,xt,xv,st,sv,base={k:ref[k] for k in ("X","multi","likes")})
    evaluate(v,full,"all")
    np.savez(FOLDER/"preds.npz",**{k:s for k,s in full.items() if k not in ref.files})


if __name__ == "__main__":
    main()
