"""Price-only baseline: predict the sign of each abnormal-return segment from pre-event features.

Split by time: train 2015-2021, validate 2022 (pick hyperparameters by validation AUC),
test 2023-2024. The test years are only scored with --test (look at them once).
With --test the chosen model is refit on 2015-2022 before predicting 2023-2024 (design choice).

Usage: python scripts/run_baseline.py            (validation only)
       python scripts/run_baseline.py --test     (also scores the test years)
Writes data/predictions_baseline.csv (out-of-sample predictions only) and prints a metrics table.
"""
import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import MODELING  # noqa: E402
from src.features import FEATURES  # noqa: E402
from src.metrics import score, score_with_ci  # noqa: E402

TRAIN, VAL, TEST = range(2015, 2022), [2022], [2023, 2024]
TARGETS = ["overnight", "day1", "drift"]

# Hyperparameter grids (design choices, kept small because the sample is small)
GRIDS = {
    "logit": [{"C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0]],
    "xgb": [{"max_depth": d, "n_estimators": n, "learning_rate": lr}
            for d, n, lr in itertools.product([2, 3], [100, 300], [0.03, 0.1])],
}


def make_model(kind, params):
    if kind == "logit":  # median imputation and scaling are fit on the training rows only
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, **params))
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, random_state=0, **params)  # NaN ok


p = argparse.ArgumentParser()
p.add_argument("--features", default=str(MODELING / "data" / "features_8k_202.csv"))
p.add_argument("--out", default=str(MODELING / "data" / "predictions_baseline.csv"))
p.add_argument("--test", action="store_true")
args = p.parse_args()

df = pd.read_csv(args.features, parse_dates=["t1"])
df["year"] = df["t1"].dt.year
df["split"] = df["year"].map(lambda y: "train" if y in TRAIN else "val" if y in VAL else "test")
pred = df[["ticker", "accession", "t1", "session", "split"]].copy()
report = []

for target in TARGETS:
    d = df[df[f"ar_{target}"].notna()]
    y = (d[f"ar_{target}"] > 0).astype(int)
    tr, va, te = (d["split"] == s for s in ["train", "val", "test"])
    for kind, grid in GRIDS.items():
        # choose hyperparameters on the validation year
        fits = []
        for params in grid:
            m = make_model(kind, params).fit(d.loc[tr, FEATURES], y[tr])
            prob = m.predict_proba(d.loc[va, FEATURES])[:, 1]
            fits.append((score(y[va], prob, d.loc[va, f"ar_{target}"])["auc"], params, prob))
        best_auc, best, prob_val = max(fits, key=lambda f: f[0])
        col = f"{kind}_{target}"
        pred.loc[d.index[va], col] = prob_val
        rows = [("val", va, prob_val)]
        if args.test:
            m = make_model(kind, best).fit(d.loc[tr | va, FEATURES], y[tr | va])
            prob_test = m.predict_proba(d.loc[te, FEATURES])[:, 1]
            pred.loc[d.index[te], col] = prob_test
            rows.append(("test", te, prob_test))
        for split, mask, prob in rows:
            ci = score_with_ci(y[mask], prob, d.loc[mask, f"ar_{target}"])
            report.append({"target": target, "model": kind, "split": split, "n": int(mask.sum()),
                           "base_rate_up": y[mask].mean(), "params": best,
                           **{k: f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for k, (v, lo, hi) in ci.items()}})

pred.to_csv(args.out, index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 60)
print(pd.DataFrame(report).to_string(index=False))
print(f"saved predictions to {args.out}")
