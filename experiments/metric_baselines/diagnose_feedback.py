"""Audit recorded skips and query history without fitting a model or reading test labels."""
import argparse
from pathlib import Path

import pandas as pd

from compare import signal_targets
from features import _normalize_text
from like_hits import evaluate_like_hits
from slates import load_slates_at_depths


def audit(train10, train, val, output):
    output.mkdir(parents=True, exist_ok=True)
    # Use the same raw skip definition as the pointwise Y experiment.
    results = []
    for label, frame in (("1-10", train10), ("1-30", train)):
        skipped = frame.loc[signal_targets(frame)["skip_penalty"] < 0]
        active = skipped[["like", "collect", "share", "comment"]].any(axis=1)
        results.append(dict(depth=label, skipped=len(skipped), active=int(active.sum()),
                            liked=int(skipped.like.sum()), requests=skipped.request_key.nunique()))
    pd.DataFrame(results).to_csv(output / "skip_conflicts.csv", index=False)

    # Count distinct requests, not post impressions. Only training interactions build the bank.
    bank = train.assign(key=train["query"].map(_normalize_text))
    repeated = bank.drop_duplicates("request_key")["key"].value_counts()
    strong = (bank.like == 1) | (bank.collect == 1) | ((bank.click == 1) & (bank.page_time >= 10))
    support = bank.loc[strong].groupby("key").user_id.nunique()
    val_query = val.drop_duplicates("request_key").set_index("request_key")["query"].map(_normalize_text)
    n = val_query.map(repeated).fillna(0)
    peers = val_query.map(support).fillna(0)
    groups = {"all": n >= 0, "unseen": n == 0, "once": n == 1, "2-4": n.between(2, 4), "5+": n >= 5}
    output_rows = []
    for name, mask in groups.items():
        subset = val.loc[val.request_key.isin(n.index[mask])]
        if subset.empty:
            continue
        for row in evaluate_like_hits(subset, {}):
            output_rows.append(dict(query_group=name, **row))
    pd.DataFrame(output_rows).to_csv(output / "original_like_hits.csv", index=False)
    # Only the candidate IDs and the original query are known at prediction time.
    # A previous request from the same user does not count as a peer.
    links = bank.loc[strong, ["key", "note_id", "user_id"]].drop_duplicates()
    links = links[links.key.ne("")].rename(columns={"user_id": "peer"})
    related = val[["request_key", "note_id", "user_id"]].merge(links, on="note_id")
    relevant = related[(related.peer != related.user_id) & (related.key != related.request_key.map(val_query))]
    support_per_text = relevant.groupby(["request_key", "key"]).peer.nunique()
    max_peers = support_per_text.groupby(level=0).max().reindex(n.index, fill_value=0)
    pd.DataFrame([dict(requests=len(n), exact=int((n > 0).sum()), distinct_users_1plus=int((peers > 0).sum()),
                       distinct_users_2plus=int((peers >= 2).sum()), alternate_1plus=int((max_peers > 0).sum()),
                       alternate_2plus=int((max_peers >= 2).sum()),
                       unseen_with_alternate=int(((n == 0) & (max_peers > 0)).sum()))]).to_csv(
                           output / "history_support.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--test-identifiers", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    slates = load_slates_at_depths(args.train, args.test_identifiers, [10, 30], include_engagement=True)
    tr, va = slates[30]
    va = va.loc[va.request_key.isin(slates[10][1].request_key)].reset_index(drop=True)
    audit(slates[10][0], tr, va, args.output)
