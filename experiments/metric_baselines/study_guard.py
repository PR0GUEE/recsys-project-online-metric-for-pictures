"""Exploratory intent guard. After reading the blind examples, try a transparent veto."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import _cluster_bootstrap
from study_data import WORK, OUT
from study_eval import score_arrays
from features import _normalize_text, _text_signals
from study_expansion import expansion_features


def shared_bigram(a, b):
    return bool(_text_signals(_normalize_text(a)).bigrams & _text_signals(_normalize_text(b)).bigrams)


def main():
    val = pd.read_parquet(WORK / "val.parquet")
    bank = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False)
    keep = bank.covered & np.array([shared_bigram(q, d) for q, d in zip(bank.original, bank.feedback_source)])
    use = val.request_key.isin(bank.request_key[keep]).to_numpy()
    models = np.load(WORK / "models.npz")
    exp = np.load(WORK / "expansion.npz")
    x = np.load(WORK / "xv.npy")
    xm, _ = expansion_features(val, bank, x, WORK / "posts.parquet")
    multi = CatBoostRegressor().load_model(str(WORK / "multi.cbm"))
    rows = []
    for model in ["Y", "pair_base", "multi"]:
        if model == "multi":
            c, d = (multi.predict(xm[k]) for k in ["C", "D"])
        else:
            c, d = (exp[model+"_"+k] for k in ["C", "D"])
        pred = dict(A=models[model], C=c, D=d, guard_D=np.where(use, d, models[model]),
                    guard_C_matched=np.where(use, c, models[model]))
        arr, starts, sizes, positive, tops = score_arrays(val, pred)
        draws = _cluster_bootstrap(arr[:, :, :1], np.ones((len(starts), 1)), val.user_id.iloc[starts])
        for a, b in [(2, 1), (3, 1), (3, 2), (4, 1), (4, 5)]:
            lo, hi = np.quantile(draws[:, a, 0] - draws[:, b, 0], [.025, .975])
            rows.append(dict(model=model, signal=list(pred)[a-1], base=list(pred)[b-1],
                             guard_requests=int(use[starts].sum()), guard_liked=int((use[starts] & (positive>0)).sum()),
                             score=arr[:, a, 0].mean(), control=arr[:, b, 0].mean(),
                             delta=(arr[:, a, 0]-arr[:, b, 0]).mean(), lo=lo, hi=hi,
                             changed_top5=int((tops[:, a] != tops[:, b]).any(axis=1).sum())))
    pd.DataFrame(rows).to_csv(OUT / "intent_guard.csv", index=False)


if __name__ == "__main__":
    main()
