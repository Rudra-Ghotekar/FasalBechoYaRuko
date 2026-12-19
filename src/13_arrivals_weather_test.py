"""Step 13: do arrivals / weather features beat the seasonal baseline?
Needs: data/onion_features.csv, data/feature_columns.txt,
       data/arrivals_clean.csv, data/weather_features.csv
Writes: data/onion_features_full.csv (price + arrivals + weather features)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

ARR_FEATURES = ["arr_t", "arr_ma7", "arr_ma30", "arr_chg7", "arr_vs_season",
                "arr_vol30", "arr_cluster_chg7"]


def arrival_features(arr):
    """Per-market arrival features using only data up to each date."""
    parts = []
    for m, g in arr.groupby("market"):
        s = g.set_index("date").arrivals_t.sort_index()
        f = pd.DataFrame({"arr_t": s})
        f["arr_ma7"] = s.rolling("7D", min_periods=2).mean()
        f["arr_ma30"] = s.rolling("30D", min_periods=5).mean()
        f["arr_chg7"] = f.arr_ma7 / f.arr_ma30 - 1
        f["arr_vol30"] = s.rolling("30D", min_periods=8).std() / f.arr_ma30
        f["market"] = m
        parts.append(f.reset_index())
    f = pd.concat(parts, ignore_index=True)

    # Seasonal arrival level from PREVIOUS years only
    f["year"], f["month"] = f.date.dt.year, f.date.dt.month
    mm = (f.groupby(["market", "year", "month"]).arr_t.mean().rename("m_mean")
            .reset_index().sort_values(["market", "month", "year"]))
    mm["season_avg"] = mm.groupby(["market", "month"]).m_mean.transform(
        lambda x: x.shift(1).expanding().mean())
    f = f.merge(mm.drop(columns="m_mean"), on=["market", "year", "month"], how="left")
    f["arr_vs_season"] = f.arr_ma30 / f.season_avg - 1

    # Arrival trend in the OTHER mandis (supply pressure around the market)
    wide = f.pivot_table(index="date", columns="market", values="arr_chg7")
    cl = []
    for m in wide.columns:
        cl.append(pd.DataFrame({"market": m, "date": wide.index,
                                "arr_cluster_chg7": wide.drop(columns=m).mean(axis=1).to_numpy()}))
    f = f.merge(pd.concat(cl), on=["market", "date"], how="left")
    return f[["market", "date"] + ARR_FEATURES]


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


# ---------- build the combined feature table ----------
df = pd.read_csv(ROOT / "data" / "onion_features.csv", parse_dates=["date"])
df = df[df.date >= "2016-01-01"]
PRICE = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
arr = pd.read_csv(ROOT / "data" / "arrivals_clean.csv", parse_dates=["date"])
wx = pd.read_csv(ROOT / "data" / "weather_features.csv", parse_dates=["date"])
WX = [c for c in wx.columns if c.startswith("wx_")]

af = arrival_features(arr)
# Leakage test: features built from data cut at 2022-12-31 must match the full run
cut = pd.Timestamp("2022-12-31")
af_cut = arrival_features(arr[arr.date <= cut])
chk = af[af.date <= cut].merge(af_cut, on=["market", "date"], suffixes=("", "_c"))
bad = [c for c in ARR_FEATURES
       if not np.allclose(chk[c].astype(float), chk[c + "_c"].astype(float), equal_nan=True)]
print("ARRIVAL LEAKAGE TEST:", "PASSED" if not bad else f"FAILED {bad}")

df = df.merge(af, on=["market", "date"], how="left").merge(wx, on="date", how="left")
print("Share of rows with arrivals value, by year:")
print(df.groupby(df.date.dt.year).arr_t.apply(lambda s: s.notna().mean()).round(2).to_string())
df.to_csv(ROOT / "data" / "onion_features_full.csv", index=False)

SETS = {"LGBM price-only": PRICE,
        "LGBM +arrivals": PRICE + ARR_FEATURES,
        "LGBM +weather": PRICE + WX,
        "LGBM +arr+weather": PRICE + ARR_FEATURES + WX}

for h in (14, 28):
    label, gap = f"crash_{h}d", pd.Timedelta(days=h + 7)
    d = df[df[label].notna()].copy()
    d[label] = d[label].astype(int)
    pr, roc, base = {}, {}, {}
    for year in range(2019, 2026):
        train = d[d.date <= pd.Timestamp(f"{year - 1}-12-31") - gap]
        test = d[d.date.dt.year == year]
        y = test[label]
        if y.sum() < 10 or y.nunique() < 2:
            continue
        wk = train.groupby("week")[label].mean()
        scores = {"Seasonal-only": test.week.map(wk).fillna(train[label].mean()).to_numpy()}
        for name, cols in SETS.items():
            scores[name] = lgbm().fit(train[cols], train[label]).predict_proba(test[cols])[:, 1]
        base[year] = y.mean()
        pr[year] = {k: average_precision_score(y, s) for k, s in scores.items()}
        roc[year] = {k: roc_auc_score(y, s) for k, s in scores.items()}
    pr, roc = pd.DataFrame(pr).T, pd.DataFrame(roc).T
    pr.insert(0, "base_rate", pd.Series(base))
    print(f"\n{'=' * 78}\nHORIZON {h} DAYS: PR-AUC by test year\n{'=' * 78}")
    print(pr.round(3).to_string())
    print("Average:\n", pr.mean().round(3).to_string())
    wins = {c: int((pr[c] > pr["Seasonal-only"]).sum()) for c in SETS}
    print(f"Years beating Seasonal-only (out of {len(pr)}):", wins)
    print(f"Years beating LGBM price-only:",
          {c: int((pr[c] > pr["LGBM price-only"]).sum()) for c in SETS if c != "LGBM price-only"})
    print(f"\nHORIZON {h} DAYS: ROC-AUC by test year")
    print(roc.round(3).to_string())
    print("Average:\n", roc.mean().round(3).to_string())

    # Which new features matter? (final model trained on everything before 2025)
    cols = PRICE + ARR_FEATURES + WX
    tr = d[d.date <= pd.Timestamp("2024-12-31") - gap]
    m = lgbm().fit(tr[cols], tr[label])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print(f"\nTop 12 features, {h}-day model (trained to 2024):")
    print(imp.head(12).round(3).to_string())
