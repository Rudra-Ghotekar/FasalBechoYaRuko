from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "onion_features.csv", parse_dates=["date"])
df = df[df.date >= "2016-01-01"]
ALL = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
CALENDAR = ["month", "week", "doy_sin", "doy_cos"]
NO_CAL = [f for f in ALL if f not in CALENDAR]


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000))


for h in (14, 28):
    label, gap = f"crash_{h}d", pd.Timedelta(days=h + 7)
    d = df[df[label].notna()].copy()
    d[label] = d[label].astype(int)
    pr, roc, base = {}, {}, {}

    for year in range(2019, 2026):
        cutoff = pd.Timestamp(f"{year - 1}-12-31")
        train = d[d.date <= cutoff - gap]
        test = d[d.date.dt.year == year]
        y = test[label]
        if y.sum() < 10 or y.nunique() < 2:
            continue

        # Seasonal-only baseline: past crash rate for the same week of year
        wk = train.groupby("week")[label].mean()
        seasonal = test["week"].map(wk).fillna(train[label].mean())

        scores = {
            "Seasonal-only": seasonal.to_numpy(),
            "LogReg (all)": logreg().fit(train[ALL], train[label])
                            .predict_proba(test[ALL])[:, 1],
            "LightGBM (all)": lgbm().fit(train[ALL], train[label])
                              .predict_proba(test[ALL])[:, 1],
            "LightGBM (no calendar)": lgbm().fit(train[NO_CAL], train[label])
                                      .predict_proba(test[NO_CAL])[:, 1],
        }
        base[year] = y.mean()
        pr[year] = {k: average_precision_score(y, s) for k, s in scores.items()}
        roc[year] = {k: roc_auc_score(y, s) for k, s in scores.items()}

    pr, roc = pd.DataFrame(pr).T, pd.DataFrame(roc).T
    pr.insert(0, "base_rate", pd.Series(base))
    print(f"\n{'=' * 70}\nHORIZON {h} DAYS: PR-AUC by test year "
          f"(base_rate = guessing level)\n{'=' * 70}")
    print(pr.round(3).to_string())
    print("Average:\n", pr.mean().round(3).to_string())
    print(f"\nHORIZON {h} DAYS: ROC-AUC by test year")
    print(roc.round(3).to_string())
    print("Average:\n", roc.mean().round(3).to_string())