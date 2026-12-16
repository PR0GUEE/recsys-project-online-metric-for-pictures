"""Reproduce the two-period Qilin check and optionally generate local SBS cards."""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from holdout_data import CACHE, WORK, prepare, frames
from holdout_eval import evaluate
from holdout_predict import predict, cosine
from lecture_pairs import fit_confidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, help="Official search_test parquet")
    parser.add_argument("--model", type=Path, help="Pinned multilingual-e5-base directory")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate CSV/JSON directory")
    parser.add_argument("--stage", choices=("all", "prepare", "train", "predict", "cosine", "eval", "sbs"),
                        default="all", help="Use one fresh QILIN_ROOT per experiment")
    args = parser.parse_args()
    if not os.getenv("QILIN_ROOT"):
        parser.error("Set QILIN_ROOT and run study_data.py in that fresh directory first.")
    if args.stage in ("prepare", "all"):
        if not (args.model and args.test):
            parser.error("--model and --test are required to prepare inputs")
        prepare(args.test, args.model)
    if args.stage in ("train", "all"):
        train, _ = frames()
        fit_confidence(train, np.load(WORK / "xt.npy"), WORK / "conf")
    for side in ("val", "test"):
        if args.stage in ("predict", "all"):
            predict(side)
        if args.stage in ("cosine", "all"):
            cosine(side)
        if args.stage in ("eval", "all"):
            evaluate(side, args.output)
    if args.stage in ("eval", "all"):
        shutil.copyfile(WORK / "conf/confidence_train.json", args.output / "confidence_train.json")
    if args.stage == "sbs":
        from study_blind import sbs
        with np.load(CACHE / "val/predictions.npz") as scores:
            sbs(scores)


if __name__ == "__main__":
    main()
