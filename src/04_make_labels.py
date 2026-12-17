from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "onion_clean.csv", parse_dates=["date"])
df = df[df.market != "Ahmednagar"]

# Variety check: price gap on days when both are reported
raw = pd.read_csv(ROOT / "data" / "onion_maharashtra_raw.csv",
                  parse_dates=["Arrival_Date"])
raw = raw[raw.Market.isin(df.market.unique())
          & raw.Arrival_Date.between("2015-01-01", "2025-11-30")]
prices = raw.pivot_table(index=["Market", "Arrival_Date"], columns="Variety",
                         values="Modal_Price", aggfunc="median")
for variety in ["Red", "Pole"]:
    ratio = (prices[variety] / prices["Other"]).dropna()
    print(f"\n{variety} vs Other: {len(ratio)} shared days, "
          f"median ratio {ratio.median():.2f}, "
          f"differ by over 15% on {((ratio - 1).abs() > 0.15).mean():.0%}")

# Labels: first trading day 14 (or 28) calendar days later, within 7 days
for h in [14, 28]:
    future = df[["market", "date", "modal_price"]].rename(
        columns={"date": "future_date", "modal_price": f"price_{h}d"}
    ).sort_values("future_date")
    df["target"] = df.date + pd.Timedelta(days=h)
    df = pd.merge_asof(
        df.sort_values("target"), future,
        left_on="target", right_on="future_date", by="market",
        direction="forward", tolerance=pd.Timedelta(days=7),
    ).drop(columns=["target", "future_date"])
    crash = df[f"price_{h}d"] <= 0.85 * df.modal_price
    df[f"crash_{h}d"] = crash.astype("Int64").where(df[f"price_{h}d"].notna())

df = df.sort_values(["market", "date"])
for col in ["crash_14d", "crash_28d"]:
    print(f"\n{col} rate by year:")
    print(df.groupby(df.date.dt.year)[col].mean().astype(float).round(2).to_string())
    print(df.groupby("market")[col].mean().astype(float).round(2).to_string())

df.to_csv(ROOT / "data" / "onion_labeled.csv", index=False)
print("\nSaved rows:", len(df))