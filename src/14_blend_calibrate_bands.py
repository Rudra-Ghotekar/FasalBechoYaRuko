"""Step 14: seasonal + LightGBM blend, probability calibration, Low/Medium/High bands.
Needs data/onion_features_full.csv and data/feature_columns.txt (from steps 5 and 13).
Writes data/oof_predictions.csv (out-of-sample predictions, one row per mandi-day).
Walk-forward: for test year Y -> model trained up to Y-2, calibrated on Y-1, tested on Y.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "onion_features_full.csv", parse_dates=["date"])
PRICE = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
WX = [c for c in df.columns if c.startswith("wx_")]
FEATS = PRICE + WX
YEARS = range(2020, 2026)
BANDS = [("Low", 0.0, 0.15), ("Medium", 0.15, 0.40), ("High", 0.40, 1.01)]


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p)).reshape(-1, 1)


def band(p):
    return pd.cut(p, [b[1] for b in BANDS] + [1.01], labels=[b[0] for b in BANDS],
                  right=False)


for h in (14, 28):
    label, gap = f"crash_{h}d", pd.Timedelta(days=h + 7)
    d = df[df[label].notna() & (df.date >= "2016-01-01")].copy()
    d[label] = d[label].astype(int)
    out = []
    for Y in YEARS:
        tr = d[d.date <= pd.Timestamp(f"{Y - 2}-12-31") - gap]
        cal = d[(d.date.dt.year == Y - 1) & (d.date <= pd.Timestamp(f"{Y - 1}-12-31") - gap)]
        te = d[d.date.dt.year == Y]
        wk = tr.groupby("week")[label].mean()
        model = lgbm().fit(tr[FEATS], tr[label])

        def scores(x):
            s = x.week.map(wk).fillna(tr[label].mean()).to_numpy()
            m = model.predict_proba(x[FEATS])[:, 1]
            return s, m, 0.5 * s + 0.5 * m

        s_c, m_c, b_c = scores(cal)
        s_t, m_t, b_t = scores(te)
        platt = LogisticRegression().fit(logit(b_c), cal[label])
        res = te[["market", "date", label]].copy()
        res["year"] = Y
        res["p_seasonal"], res["p_lgbm"], res["p_blend"] = s_t, m_t, b_t
        res["p_calibrated"] = platt.predict_proba(logit(b_t))[:, 1]
        out.append(res)
    r = pd.concat(out)
    y = r[label]
    r["band"] = band(r.p_calibrated.to_numpy())
    r.to_csv(ROOT / "data" / f"oof_predictions_{h}d.csv", index=False)

    print(f"\n{'=' * 78}\nHORIZON {h} DAYS | pooled out-of-sample {YEARS[0]}-{YEARS[-1]} "
          f"| rows {len(r)} | crash rate {y.mean():.3f}\n{'=' * 78}")
    rows = {}
    for name, col in [("Seasonal-only", "p_seasonal"), ("LightGBM", "p_lgbm"),
                      ("Blend 50/50", "p_blend"), ("Blend + calibration", "p_calibrated")]:
        rows[name] = {
            "pr_auc_pooled": average_precision_score(y, r[col]),
            "pr_auc_avg_year": np.mean([average_precision_score(g[label], g[col])
                                        for _, g in r.groupby("year")]),
            "roc_auc_pooled": roc_auc_score(y, r[col]),
            "brier": brier_score_loss(y, r[col])}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("Brier of always predicting the base rate:",
          round(brier_score_loss(y, np.full(len(y), y.mean())), 3))

    print("\nCalibration (pooled, calibrated probability, 5 equal groups):")
    cg = r.groupby(pd.qcut(r.p_calibrated, 5, duplicates="drop"), observed=True).agg(
        predicted=("p_calibrated", "mean"), actual=(label, "mean"), n=(label, "size"))
    print(cg.round(3).to_string())

    print("\nRisk bands (Low <15%, Medium 15-40%, High >=40%):")
    tb = r.groupby("band", observed=True).agg(days=(label, "size"),
                                              crash_rate=(label, "mean"),
                                              crashes=(label, "sum"))
    tb["share_of_days"] = tb.days / len(r)
    tb["share_of_all_crashes"] = tb.crashes / y.sum()
    print(tb.round(3).to_string())
    print("\nCrash rate inside the HIGH band, by year (n days in brackets):")
    hb = r[r.band == "High"].groupby("year")[label].agg(["mean", "size"]).round(2)
    print(hb.to_string())
    print("Crash rate inside the LOW band, by year:")
    print(r[r.band == "Low"].groupby("year")[label].agg(["mean", "size"]).round(2).to_string())
