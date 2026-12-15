"""Request-level historical like hits on the position-free validation slates."""

import numpy as np

from compare import _rank_candidates, _request_starts


def evaluate_like_hits(val, predictions):
    """Report each top-k hit rate overall and among requests with a like anywhere."""
    starts = _request_starts(val)
    groups = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(val)))
    ranks = np.arange(len(val)) - starts[groups] + 1
    likes = val["like"].to_numpy(dtype=bool)
    positive = np.count_nonzero(np.logical_or.reduceat(likes, starts))
    rows = []
    for model, scores in {"qilin": None, **predictions}.items():
        ordered = likes if scores is None else likes[_rank_candidates(scores, groups)]
        for k in (1, 3, 5):
            # A hit implies a like-positive request, so both cohorts share the numerator.
            hits = np.count_nonzero(np.logical_or.reduceat(ordered & (ranks <= k), starts))
            for cohort, count in (("all", len(starts)), ("like_positive", positive)):
                rows.append({
                    "model": model,
                    "metric": f"LikeHit@{k}",
                    "cohort": cohort,
                    "hits": hits,
                    "evaluated_requests": count,
                    "hit_rate": hits / count if count else None,
                })
    return rows
