"""Step 16: train the FINAL models on all labelled data and save them.
Final design (chosen from step 15): 50/50 blend of
  (a) seasonal crash rate for the week of year, and
  (b) LightGBM on price + weather features. Raw probabilities, no extra calibration.
Writes models/final_14d.joblib, models/final_28d.joblib, data/latest_predictions.csv
"""
import warnings
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier

from risk_model import score, top_factors

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "onion_features_full.csv", parse_dates=["date"])
PRICE = (ROOT / "data" / "feature_columns.txt").read_text().split("\n")
FEATS = PRICE + [c for c in df.columns if c.startswith("wx_")]

latest_rows = []
for h in (14, 28):
    label = f"crash_{h}d"
    d = df[df[label].notna() & (df.date >= "2016-01-01")].copy()
    d[label] = d[label].astype(int)
    model = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(d[FEATS], d[label])
    bundle = {
        "horizon_days": h, "crash_threshold": 0.15, "features": FEATS,
        "model": model, "week_rate": d.groupby("week")[label].mean().to_dict(),
        "base_rate": float(d[label].mean()),
        "trained_rows": int(len(d)),
        "trained_from": str(d.date.min().date()), "trained_to": str(d.date.max().date()),
        "bands": {"Low": "<15%", "Medium": "15-40%", "High": ">=40%"},
    }
    joblib.dump(bundle, ROOT / "models" / f"final_{h}d.joblib")
    print(f"Saved models/final_{h}d.joblib | rows {len(d)} | "
          f"labelled data {bundle['trained_from']} to {bundle['trained_to']} | "
          f"crash rate {bundle['base_rate']:.3f}")

    # Latest available row per mandi (features need no label, so this works for
    # the most recent days too). This is a HISTORICAL demo, not a live prediction.
    last = df.sort_values("date").groupby("market").tail(1).copy()
    last = last.dropna(subset=["modal_price"])
    sc = score(bundle, last)
    last = last[["market", "date", "modal_price"]].join(sc)
    last["horizon_days"] = h
    last["main_factors"] = top_factors(bundle, df.loc[last.index], 3)
    latest_rows.append(last)

res = pd.concat(latest_rows).sort_values(["market", "horizon_days"])
res.to_csv(ROOT / "data" / "latest_predictions.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print("\nLatest available data per mandi (historical demo, NOT a live prediction):")
print(res[["market", "date", "modal_price", "horizon_days", "p_seasonal",
           "p_lgbm", "p_blend", "band"]].round(3).to_string(index=False))
print("\nMain factors (LightGBM part only):")
for r in res.itertuples():
    print(f"{r.market} | {r.horizon_days}d | {r.main_factors}")
