from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "onion_features.csv", parse_dates=["date"])
FEATURES = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
df = df[df.date >= "2016-01-01"]

TRAIN_END, VAL_END = pd.Timestamp("2022-12-31"), pd.Timestamp("2023-12-31")


def split(h):
    """Chronological split with a purge gap so labels never reach the next period."""
    gap = pd.Timedelta(days=h + 7)
    label = f"crash_{h}d"
    d = df[df[label].notna()].copy()
    d[label] = d[label].astype(int)
    train = d[d.date <= TRAIN_END - gap]
    val = d[(d.date > TRAIN_END) & (d.date <= VAL_END - gap)]
    test = d[d.date > VAL_END]
    return train, val, test, label


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return thr[np.argmax(f1)]


def metrics(y, score, pred, prob=True):
    return {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "brier": brier_score_loss(y, score) if prob else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "flagged": pred.mean(),
    }


def make_models():
    return {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                   n_jobs=-1, random_state=42)),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=42, verbose=-1),
    }


for h in (14, 28):
    train, val, test, label = split(h)
    ytr, yva, yte = train[label], val[label], test[label]
    print(f"\n{'=' * 70}\nHORIZON {h} DAYS | train {len(train)} "
          f"({ytr.mean():.3f}) | val {len(val)} ({yva.mean():.3f}) "
          f"| test {len(test)} ({yte.mean():.3f})\n{'=' * 70}")

    rows = {}
    # Baselines (no training). Rules use fixed, pre-set thresholds.
    for name, col, sign, cut in [
        ("Rule: falling trend (chg_14d <= -10%)", "chg_14d", -1, 0.10),
        ("Rule: price spike (price >= 15% above 30d avg)", "price_vs_ma30", 1, 0.15),
    ]:
        sv = (sign * val[col]).fillna(0)
        st = (sign * test[col]).fillna(0)
        rows[name] = {**{"val_pr_auc": average_precision_score(yva, sv)},
                      **metrics(yte, st, (st >= cut).astype(int), prob=False)}
    # Prior: always predict the training crash rate (no skill)
    prior = np.full(len(test), ytr.mean())
    rows["Prior (training crash rate)"] = {
        "val_pr_auc": yva.mean(), "pr_auc": yte.mean(), "roc_auc": 0.5,
        "brier": brier_score_loss(yte, prior), "precision": np.nan,
        "recall": np.nan, "f1": np.nan, "flagged": np.nan}

    fitted, test_probs = {}, {}
    for name, model in make_models().items():
        model.fit(train[FEATURES], ytr)
        pv = model.predict_proba(val[FEATURES])[:, 1]
        pt = model.predict_proba(test[FEATURES])[:, 1]
        thr = best_f1_threshold(yva, pv)  # chosen on validation only
        rows[name] = {"val_pr_auc": average_precision_score(yva, pv),
                      **metrics(yte, pt, (pt >= thr).astype(int))}
        fitted[name], test_probs[name] = (model, thr), pt

    table = pd.DataFrame(rows).T[["val_pr_auc", "pr_auc", "roc_auc", "brier",
                                  "precision", "recall", "f1", "flagged"]]
    table = table.rename(columns={"pr_auc": "test_pr_auc", "roc_auc": "test_roc_auc",
                                  "brier": "test_brier", "precision": "test_prec",
                                  "recall": "test_recall", "f1": "test_f1",
                                  "flagged": "test_flagged"})
    print("\nTEST results (ML thresholds chosen on validation):")
    print(table.astype(float).round(3).to_string())

    best = max(fitted, key=lambda n: rows[n]["val_pr_auc"])
    model, thr = fitted[best]
    pt = test_probs[best]
    print(f"\nBest on validation PR-AUC: {best} (threshold {thr:.3f})")
    print("Confusion matrix on test [[TN FP], [FN TP]]:")
    print(confusion_matrix(yte, (pt >= thr).astype(int)))
    cal = pd.DataFrame({"p": pt, "y": yte.to_numpy()})
    cal = cal.groupby(pd.qcut(cal.p, 5, duplicates="drop"), observed=True).agg(
        avg_predicted=("p", "mean"), actual_rate=("y", "mean"), n=("y", "size"))
    print("Calibration on test (5 groups):")
    print(cal.round(3).to_string())

    lgb = fitted["LightGBM"][0]
    imp = pd.Series(lgb.booster_.feature_importance("gain"), index=FEATURES)
    print("\nLightGBM top 10 features (gain):")
    print((imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_string())

    joblib.dump({k: v[0] for k, v in fitted.items()}, ROOT / "models" / f"models_{h}d.joblib")
    out = test[["market", "date", "modal_price", label]].copy()
    for name, p in test_probs.items():
        out[name] = p
    out.to_csv(ROOT / "data" / f"test_predictions_{h}d.csv", index=False)

print("\nDone. Models saved in models/, predictions in data/")