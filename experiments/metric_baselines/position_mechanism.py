"""Train-only diagnostics of logged rank, skips and subsequent reactions in Qilin."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import _normalize_text
from position_audit import GROUP_LABELS, POSITION_LIMIT, POSITION_TO_GROUP
from slates import load_slates_at_depths


def contrast(counts, cluster):
    """Difference of two rates and pointwise cluster-robust normal interval.

    Each row contributes [successes A, trials A, successes B, trials B].
    Rows may contain fractional successes for equally weighted pair CTRs.
    """
    totals = counts.groupby(cluster, sort=False).sum().to_numpy(dtype=float)
    a, n, b, m = totals.sum(axis=0)
    rates = dict(rate_a=a / n if n else None, rate_b=b / m if m else None,
                 clusters=len(totals), difference=None, ci_low=None, ci_high=None)
    if n and m:
        diff = a / n - b / m
        rates["difference"] = diff
        k = len(totals)
        residual = totals @ np.array([1 / n, -a / n**2, -1 / m, b / m**2])
        if k > 1 and not np.allclose(residual, 0):
            margin = 1.96 * np.linalg.norm(residual) * np.sqrt(k / (k - 1))
            rates.update(ci_low=diff - margin, ci_high=diff + margin)
    return rates


def gradients(frame):
    """Compare raw CTR with equally weighted CTRs on common support."""
    data = frame.assign(band=frame.position.map(POSITION_TO_GROUP))
    frequency = data.drop_duplicates("request_key")["query"].value_counts()
    top = frequency.nlargest(50, keep="all")
    cohorts = {"all": frequency, "5+": frequency[frequency >= 5], "top50_with_ties": top}
    raw, rows = [], []
    for cohort, texts in cohorts.items():
        subset = data.loc[data["query"].isin(texts.index)]
        ranks = subset.groupby("position").click.agg(impressions="size", clicks="sum", ctr="mean")
        raw.append(ranks.reset_index().assign(cohort=cohort))
        for keys in (["query"], ["query", "note_id"], ["query", "note_id", "user_id"]):
            units = subset
            if len(keys) > 1:
                units = units[units.duplicated(keys, keep=False) & units["query"].ne("")]
            stats = units.groupby([*keys, "band"], sort=False).click.agg(["sum", "size"])
            bands = stats.unstack("band", fill_value=0).reindex(
                columns=pd.MultiIndex.from_product([["sum", "size"], GROUP_LABELS]), fill_value=0
            )
            for later in GROUP_LABELS[1:]:
                earlier = GROUP_LABELS[0]
                ab = bands.loc[:, [("sum", earlier), ("size", earlier), ("sum", later), ("size", later)]].copy()
                ab.columns = ["a", "n", "b", "m"]
                for minimum in ([0] if len(keys) == 1 else [1, 2]):
                    valid = (ab.n.ge(minimum) & ab.m.ge(minimum)) if minimum else (ab.n + ab.m > 0)
                    paired = ab.loc[valid]
                    counts = paired
                    if minimum:
                        counts = paired.assign(a=paired.a / paired.n, b=paired.b / paired.m, n=1, m=1)
                    rows.append(dict(
                        cohort=cohort, cohort_queries=len(texts), min_requests=texts.min(),
                        unit={1: "impression", 2: "query_note", 3: "query_note_user"}[len(keys)],
                        min_per_band=minimum, band_a=earlier, band_b=later,
                        matched_units=len(paired) if minimum else None,
                        impressions_a=paired.n.sum(), impressions_b=paired.m.sum(),
                        clicks_a=paired.a.sum(), clicks_b=paired.b.sum(),
                        **contrast(counts, counts.index.get_level_values("query")),
                    ))
    return pd.concat(raw, ignore_index=True), pd.DataFrame(rows)


def symmetric_neighbors(frame):
    """Keep distinct inactive posts at equal original-rank distances from the deepest click."""
    deepest = frame.position.where(frame.click.eq(1)).groupby(frame.request_key).transform("max")
    inactive = ~frame[["click", "like", "collect", "share", "comment"]].any(axis=1)
    unique = ~frame.duplicated(["request_key", "position"], keep=False)
    candidates = frame.loc[inactive & unique & deepest.notna()].copy()
    candidates["gap"] = candidates.position - deepest.loc[candidates.index]
    candidates["distance"] = candidates.gap.abs()
    matched = candidates.duplicated(["request_key", "distance"], keep=False) & candidates.distance.gt(0)
    return candidates.loc[matched].copy()


def next_exposure(neighbors, frame, same_query):
    """Find the first recorded later request, with no overlap in request times."""
    keys = ["user_id", "note_id"]
    if same_query:
        keys.append("query")
        neighbors = neighbors[neighbors["query"].ne("")]
    outcomes = frame[keys + ["request_start", "request_key", "position", "click", "like"]].copy()
    outcomes["strong"] = (frame.like.eq(1) | frame.collect.eq(1) |
                          (frame.click.eq(1) & frame.page_time.ge(10))).astype(int)
    # A tie for earliest repeat is ambiguous. Do not silently use a later outcome.
    tied = outcomes.duplicated(keys + ["request_start"], keep=False)
    outcomes.loc[tied, ["request_key", "position", "click", "like", "strong"]] = np.nan
    outcomes = outcomes.rename(columns={k: "next_" + k for k in outcomes.columns if k not in keys})
    return pd.merge_asof(
        neighbors.sort_values("request_end"), outcomes.sort_values("next_request_start"),
        left_on="request_end", right_on="next_request_start", by=keys,
        direction="forward", allow_exact_matches=False,
    )


def repeat_rates(frame):
    neighbors = symmetric_neighbors(frame)
    rows = []
    for same_query in (False, True):
        followup = next_exposure(neighbors, frame, same_query)
        index = ["user_id", "request_key", "distance"]
        above = followup[followup.gap < 0].set_index(index)
        below = followup[followup.gap > 0].set_index(index)
        pairs = above.join(below, lsuffix="_a", rsuffix="_b")
        for group, sample in (("1-2", pairs[pairs.index.get_level_values("distance") <= 2]),
                              ("all", pairs)):
            both = sample.next_request_key_a.notna() & sample.next_request_key_b.notna()
            together = both & sample.next_request_key_a.eq(sample.next_request_key_b)
            similar_rank = together & sample.next_position_a.map(POSITION_TO_GROUP).eq(
                sample.next_position_b.map(POSITION_TO_GROUP)
            )
            for subset, selected in (("per_side", sample), ("both", sample[both]),
                                     ("same_repeat_request", sample[together]),
                                     ("same_repeat_request_and_band", sample[similar_rank])):
                for outcome in ("click", "strong", "like"):
                    a = selected[f"next_{outcome}_a"]
                    b = selected[f"next_{outcome}_b"]
                    counts = pd.DataFrame(dict(a=a.fillna(0), n=a.notna().astype(int),
                                               b=b.fillna(0), m=b.notna().astype(int)))
                    counts = counts.loc[(counts.n + counts.m) > 0]
                    rows.append(dict(
                        same_query=same_query, distance=group, subset=subset, outcome=outcome,
                        eligible_pairs=len(sample), eligible_requests=sample.index.get_level_values("request_key").nunique(),
                        both_repeat=both.sum(), same_repeat_request=together.sum(),
                        repeats_a=a.count(), repeats_b=b.count(), positives_a=a.sum(), positives_b=b.sum(),
                        only_a_positive_paired=(a.eq(1) & b.eq(0)).sum(),
                        only_b_positive_paired=(b.eq(1) & a.eq(0)).sum(),
                        mean_repeat_rank_a=selected.next_position_a.mean(),
                        mean_repeat_rank_b=selected.next_position_b.mean(),
                        **contrast(counts, counts.index.get_level_values("user_id")),
                    ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test-identifiers", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    fit = load_slates_at_depths(args.train, args.test_identifiers, [POSITION_LIMIT],
                                include_engagement=True)[POSITION_LIMIT][0]
    fit["query"] = fit["query"].map(_normalize_text)
    ranks, matched = gradients(fit)
    repeats = repeat_rates(fit)
    args.output.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(args.output / "raw_rank.csv", index=False)
    matched.to_csv(args.output / "gradient.csv", index=False)
    repeats.to_csv(args.output / "repeat.csv", index=False)
    metadata = dict(
        split="fit only, slates.load_slates_at_depths, original positions 1-30",
        candidates=len(fit), requests=fit.request_key.nunique(), users=fit.user_id.nunique(),
        queries=fit["query"].nunique(), empty_query_rows=int(fit["query"].eq("").sum()),
        tied_position_rows=int(fit.duplicated(["request_key", "position"], keep=False).sum()),
        tied_user_note_start_rows=int(fit.duplicated(["user_id", "note_id", "request_start"], keep=False).sum()),
        gradients="A = 1-2, B = later. Query frequencies count distinct fit request keys with candidates "
                  "after features._normalize_text. Raw CTR pools impressions. Matched CTR averages unit CTRs "
                  "equally, including zero-click units meeting minimum support per band. Cohorts overlap.",
        repeats="A = above and B = below the deepest clicked original rank. Both initial posts must have "
                "no click or active action, unique position and equal distance from this rank. "
                "Use the first subsequent train request exposing that user to that post, with start "
                "strictly after original end. same_query restricts this search to equal normalized text. "
                "per_side excludes missing or tied repeats separately. both requires both posts to recur. "
                "same_repeat_request additionally requires that their first repeat be together. "
                "same_repeat_request_and_band also requires the same repeat rank band "
                "(1-2, 3-5, 6-10, 11-20, 21-30). strong = like, collect, or clicked with page_time >= 10.",
        uncertainty="Difference A minus B. Pointwise approximate 95% normal intervals using linearized "
                    "ratios clustered on normalized query for gradient or user for repeat, corrected by "
                    "K/(K-1) in variance. Blank for unidentifiable or degenerate variance. Rare events and "
                    "few clusters make intervals unreliable. No correction for multiple comparisons.",
        limits="Rank, re-exposure and follow-up rank are selected. Intent and user mix can change. "
               "The log does not measure attention or establish a causal rejection or rank effect.",
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
