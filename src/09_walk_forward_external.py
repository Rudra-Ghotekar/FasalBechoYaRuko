from pathlib import Path
import warnings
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
ext = pd.read_csv(ROOT / "data" / "onion_external.csv", parse_dates=["date"])
df = df[df.date >= "2016-01-01"].merge(ext, on="date", how="left")
df["price_vs_nat"] = df.modal_price / df.ext_nat_price - 1

ALL = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
EXT = [c for c in df.columns if c.startswith("ext_") and c != "ext_nat_price"]
EXT += ["price_vs_nat"]
print("External features:", len(EXT))


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.3))


for h in (14, 28):
    label, gap = f"crash_{h}d", pd.Timedelta(days=h + 7)
    d = df[df[label].notna()].copy()
    d[label] = d[label].astype(int)
    pr, roc, base = {}, {}, {}
    for year in range(2019, 2026):
        cutoff = pd.Timestamp(f"{year - 1}-12-31")
        train, test = d[d.date <= cutoff - gap], d[d.date.dt.year == year]
        y = test[label]
        if y.sum() < 10 or y.nunique() < 2:
            continue
        wk = train.groupby("week")[label].mean()
        scores = {
            "Seasonal-only": test["week"].map(wk).fillna(train[label].mean()),
            "LightGBM (all)": lgbm().fit(train[ALL], train[label])
                              .predict_proba(test[ALL])[:, 1],
            "LightGBM (all+ext)": lgbm().fit(train[ALL + EXT], train[label])
                                  .predict_proba(test[ALL + EXT])[:, 1],
            "LogReg (all+ext)": logreg().fit(train[ALL + EXT], train[label])
                                .predict_proba(test[ALL + EXT])[:, 1],
        }
        base[year] = y.mean()
        pr[year] = {k: average_precision_score(y, s) for k, s in scores.items()}
        roc[year] = {k: roc_auc_score(y, s) for k, s in scores.items()}
    pr, roc = pd.DataFrame(pr).T, pd.DataFrame(roc).T
    pr.insert(0, "base_rate", pd.Series(base))
    print(f"\n{'=' * 70}\nHORIZON {h} DAYS: PR-AUC by test year\n{'=' * 70}")
    print(pr.round(3).to_string())
    print("Average:\n", pr.mean().round(3).to_string())
    print(f"\nHORIZON {h} DAYS: ROC-AUC by test year")
    print(roc.round(3).to_string())
    print("Average:\n", roc.mean().round(3).to_string())