from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {7: 2, 14: 3, 30: 5, 60: 10, 90: 15}  # window days: min observations

FEATURES = (
    ["modal_price", "range_ratio", "gap_days", "vol_30d"]
    + [f"ma_{w}" for w in WINDOWS]
    + ["price_vs_ma7", "price_vs_ma30", "price_vs_ma90"]
    + ["chg_7d", "chg_14d", "chg_30d"]
    + ["price_vs_seasonal", "price_vs_prev_year"]
    + ["month", "week", "doy_sin", "doy_cos"]
    + ["nearby_mean", "price_vs_nearby", "nearby_chg_7d"]
)


def lag_values(g, days):
    """Latest price on or before (date - days), within 5 days. Past only."""
    left = pd.DataFrame({"pos": np.arange(len(g)),
                         "target": g["date"] - pd.Timedelta(days=days)}
                        ).sort_values("target")
    right = g[["date", "modal_price"]].rename(
        columns={"date": "lag_date", "modal_price": "lag_price"})
    out = pd.merge_asof(left, right, left_on="target", right_on="lag_date",
                        direction="backward", tolerance=pd.Timedelta(days=5))
    return out.sort_values("pos")["lag_price"].to_numpy()


def market_features(g):
    g = g.sort_values("date").reset_index(drop=True)
    p = g.set_index("date")["modal_price"]
    for w, mp in WINDOWS.items():
        g[f"ma_{w}"] = p.rolling(f"{w}D", min_periods=mp).mean().to_numpy()
    for w in (7, 30, 90):
        g[f"price_vs_ma{w}"] = g["modal_price"] / g[f"ma_{w}"] - 1
    for d in (7, 14, 30):
        g[f"chg_{d}d"] = g["modal_price"] / lag_values(g, d) - 1
    g["vol_30d"] = p.pct_change().rolling("30D", min_periods=8).std().to_numpy()
    g["gap_days"] = g["date"].diff().dt.days
    g["range_ratio"] = (g["max_price"] - g["min_price"]) / g["modal_price"]
    return g


def nearby_features(df):
    wide = df.pivot(index="date", columns="market", values="modal_price")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    wide = wide.ffill(limit=3)  # carries past prices forward only
    parts = []
    for m in wide.columns:
        others = wide.drop(columns=m).mean(axis=1)
        parts.append(pd.DataFrame({
            "market": m, "date": wide.index,
            "nearby_mean": others.to_numpy(),
            "nearby_chg_7d": (others / others.shift(7) - 1).to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def build_features(df):
    df = pd.concat([market_features(g) for _, g in df.groupby("market")],
                   ignore_index=True)
    df["year"], df["month"] = df.date.dt.year, df.date.dt.month
    df["week"] = df.date.dt.isocalendar().week.astype(int)
    doy = df.date.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Seasonal reference built from PREVIOUS years only
    monthly = (df.groupby(["market", "year", "month"]).modal_price.mean()
                 .rename("m_mean").reset_index()
                 .sort_values(["market", "month", "year"]))
    grp = monthly.groupby(["market", "month"]).m_mean
    monthly["seasonal_avg"] = grp.transform(lambda s: s.shift(1).expanding().mean())
    monthly["prev_year_month"] = grp.shift(1)
    df = df.merge(monthly.drop(columns="m_mean"), on=["market", "year", "month"],
                  how="left")
    df["price_vs_seasonal"] = df.modal_price / df.seasonal_avg - 1
    df["price_vs_prev_year"] = df.modal_price / df.prev_year_month - 1

    df = df.merge(nearby_features(df), on=["market", "date"], how="left")
    df["price_vs_nearby"] = df.modal_price / df.nearby_mean - 1
    return df.sort_values(["market", "date"]).reset_index(drop=True)


raw = pd.read_csv(ROOT / "data" / "onion_labeled_other.csv", parse_dates=["date"])
full = build_features(raw)

# Leakage test: features computed with data only up to the cutoff must match
cutoff = pd.Timestamp("2022-12-31")
part = build_features(raw[raw.date <= cutoff])
a = full[full.date <= cutoff].reset_index(drop=True)
bad = [c for c in FEATURES
       if not np.allclose(a[c].astype(float), part[c].astype(float),
                          equal_nan=True)]
assert len(a) == len(part), "Row counts differ"
print("LEAKAGE TEST:", "PASSED" if not bad else f"FAILED for {bad}")

# 2015 is only a warm-up year for rolling windows and seasonal averages
model = full[full.date >= "2016-01-01"].copy()
print("\nRows from 2016:", len(model))
print("\nMissing values per feature (from 2016):")
print(model[FEATURES].isna().sum().to_string())

split = pd.cut(model.date, [pd.Timestamp("2015-12-31"), pd.Timestamp("2022-12-31"),
                            pd.Timestamp("2023-12-31"), pd.Timestamp("2025-12-31")],
               labels=["train 2016-22", "val 2023", "test 2024-25"])
for h in (14, 28):
    s = model.groupby(split, observed=True)[f"crash_{h}d"].agg(
        rows="count", crash_rate=lambda x: round(x.astype(float).mean(), 3))
    print(f"\nLabelled rows and crash rate, {h}-day target:")
    print(s.to_string())

full.to_csv(ROOT / "data" / "onion_features.csv", index=False)
(ROOT / "data" / "feature_columns.txt").write_text("\n".join(FEATURES))
print("\nSaved data/onion_features.csv and data/feature_columns.txt")