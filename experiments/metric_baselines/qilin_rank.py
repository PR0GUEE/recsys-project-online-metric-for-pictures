"""Lightweight re-ranker. Use one query at a time, in the original Qilin order."""
import json
from pathlib import Path
import numpy as np


def score_exceptions(pos, marked, prior, curve, factors):
    base = curve[np.asarray(pos)-1]
    factor = np.where(marked, factors["marked"], 1.)
    history = np.select([prior == 3, prior > 0], [factors["active"], factors["silent"]], default=1.)
    # Joint state gets its own factor, no assumption of independence.
    both = np.where(marked & (prior > 0), factors["both"], factor * history)
    return {"mark": base * factor, "repeat": base * history, "both": base * both}


def rerank(positions, commercial_flag, shown_before, reacted_before, weights):
    """Return original row indices in the proposed order. Positions are 1-based, from 1 to 30."""
    params = json.loads(Path(weights).read_text())["click"]
    prior = np.select([np.asarray(reacted_before, bool), np.asarray(shown_before, bool)], [3, 1], default=0)
    scores = score_exceptions(positions, np.asarray(commercial_flag) != 0, prior,
                              np.asarray(params["curve"]), params["factors"])
    return np.argsort(-scores["both"], kind="stable")
