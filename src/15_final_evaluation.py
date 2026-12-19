"""Step 15: final walk-forward evaluation with a better calibration scheme.
Step 14 calibrated on ONE previous year (unstable). Here:
  1) raw predictions (seasonal, LightGBM, 50/50 blend) for test years 2019-2025,
     each from a model trained only on data before that year;
  2) calibration (Platt) for test year Y is fitted on ALL earlier out-of-sample
     predictions (purged so no label overlaps year Y);
  3) evaluation on 2021-2025, raw vs calibrated, with Low/Medium/High bands.
Needs data/onion_features_full.csv and data/feature_columns.txt.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "onion_features_full.csv", parse_dates=["date"])
PRICE = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
WX = [c for c in df.columns if c.startswith("wx_")]
FEATS = PRICE + WX
EVAL_YEARS = range(2021, 2026)
CUTS, NAMES = [0, 0.15, 0.40, 1.01], ["Low", "Medium", "High"]


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    return np.log(p / (1 - p)).reshape(-1, 1)


def report(r, label, col, title):
    y = r[label]
    r = r.assign(band=pd.cut(r[col], CUTS, labels=NAMES, right=False))
    print(f"\n--- {title} ---")
    cg = r.groupby(pd.qcut(r[col], 5, duplicates="drop"), observed=True).agg(
        predicted=(col, "mean"), actual=(label, "mean"), n=(label, "size"))
    cg.index = [f"group {i + 1}" for i in range(len(cg))]
    print(cg.round(3).to_string())
    tb = r.groupby("band", observed=True).agg(days=(label, "size"),
                                              crash_rate=(label, "mean"),
                                              crashes=(label, "sum"))
    tb["share_of_days"] = tb.days / len(r)
    tb["share_of_crashes"] = tb.crashes / y.sum()
    print(tb.round(3).to_string())
    for b in ("High", "Low"):
        t = r[r.band == b].groupby("year")[label].agg(["mean", "size"]).round(2)
        print(f"{b} band by year (crash rate, days):",
              {int(k): (v["mean"], int(v["size"])) for k, v in t.iterrows()})


for h in (14, 28):
    label, gap = f"crash_{h}d", pd.Timedelta(days=h + 7)
    d = df[df[label].notna() & (df.date >= "2016-01-01")].copy()
    d[label] = d[label].astype(int)

    # 1) raw out-of-sample predictions for 2019-2025
    parts = []
    for Y in range(2019, 2026):
        tr = d[d.date <= pd.Timestamp(f"{Y - 1}-12-31") - gap]
        te = d[d.date.dt.year == Y]
        wk = tr.groupby("week")[label].mean()
        s = te.week.map(wk).fillna(tr[label].mean()).to_numpy()
        m = lgbm().fit(tr[FEATS], tr[label]).predict_proba(te[FEATS])[:, 1]
        res = te[["market", "date", label]].copy()
        res["year"] = Y
        res["p_seasonal"], res["p_lgbm"], res["p_blend"] = s, m, 0.5 * s + 0.5 * m
        parts.append(res)
    oof = pd.concat(parts)

    # 2) calibration from earlier out-of-sample predictions only
    oof["p_cal"] = np.nan
    for Y in EVAL_YEARS:
        cal = oof[(oof.year < Y) & (oof.date <= pd.Timestamp(f"{Y - 1}-12-31") - gap)]
        platt = LogisticRegression().fit(logit(cal.p_blend), cal[label])
        idx = oof.year == Y
        oof.loc[idx, "p_cal"] = platt.predict_proba(logit(oof.loc[idx, "p_blend"]))[:, 1]
    ev = oof[oof.year.isin(EVAL_YEARS)].copy()
    ev.to_csv(ROOT / "data" / f"final_oof_{h}d.csv", index=False)
    y = ev[label]

    print(f"\n{'=' * 78}\nHORIZON {h} DAYS | out-of-sample {EVAL_YEARS[0]}-{EVAL_YEARS[-1]} "
          f"| rows {len(ev)} | crash rate {y.mean():.3f}\n{'=' * 78}")
    rows = {}
    for name, col in [("Seasonal-only", "p_seasonal"), ("LightGBM", "p_lgbm"),
                      ("Blend raw", "p_blend"), ("Blend calibrated", "p_cal")]:
        rows[name] = {
            "pr_auc_pooled": average_precision_score(y, ev[col]),
            "pr_auc_avg_year": np.mean([average_precision_score(g[label], g[col])
                                        for _, g in ev.groupby("year")]),
            "roc_auc_pooled": roc_auc_score(y, ev[col]),
            "brier": brier_score_loss(y, ev[col])}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("Brier if always predicting the base rate:",
          round(brier_score_loss(y, np.full(len(y), y.mean())), 3))
    print("\nPR-AUC by year (Seasonal / Blend raw / Blend calibrated):")
    for yr, g in ev.groupby("year"):
        print(yr, "base", round(g[label].mean(), 3), "|",
              *[round(average_precision_score(g[label], g[c]), 3)
                for c in ("p_seasonal", "p_blend", "p_cal")])
    report(ev, label, "p_blend", "Blend RAW probabilities")
    report(ev, label, "p_cal", "Blend CALIBRATED probabilities")
