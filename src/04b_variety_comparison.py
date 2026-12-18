from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ["Lasalgaon", "Lasalgaon (Niphad)", "Lasalgaon (Vinchur)",
           "Pimpalgaon", "Pimpalgaon Baswant (Saykheda)", "Yeola"]

raw = pd.read_csv(ROOT / "data" / "onion_maharashtra_raw.csv",
                  parse_dates=["Arrival_Date"])
raw = raw[raw.Market.isin(MARKETS)
          & raw.Arrival_Date.between("2015-01-01", "2025-11-30")].drop_duplicates()
raw = raw[(raw.Modal_Price > 0) & (raw.Min_Price <= raw.Modal_Price)
          & (raw.Modal_Price <= raw.Max_Price)]


def build_daily(d):
    out = (d.groupby(["District", "Market", "Arrival_Date"], as_index=False)
             .agg(min_price=("Min_Price", "min"), max_price=("Max_Price", "max"),
                  modal_price=("Modal_Price", "median"),
                  source_rows=("Modal_Price", "size"))
             .rename(columns={"Arrival_Date": "date"}))
    out.columns = out.columns.str.lower()
    return out.sort_values(["market", "date"]).reset_index(drop=True)


def add_labels(df):
    for h in (14, 28):
        future = (df[["market", "date", "modal_price"]]
                  .rename(columns={"date": "future_date",
                                   "modal_price": f"price_{h}d"})
                  .sort_values("future_date"))
        df = df.assign(target=df.date + pd.Timedelta(days=h)).sort_values("target")
        df = pd.merge_asof(df, future, left_on="target", right_on="future_date",
                           by="market", direction="forward",
                           tolerance=pd.Timedelta(days=7))
        df = df.drop(columns=["target", "future_date"])
        crash = df[f"price_{h}d"] <= 0.85 * df.modal_price
        df[f"crash_{h}d"] = crash.astype("Int64").where(df[f"price_{h}d"].notna())
    return df.sort_values(["market", "date"]).reset_index(drop=True)


def noise(df):
    change = df.groupby("market").modal_price.pct_change()
    gap = df.groupby("market").date.diff().dt.days
    return change[gap <= 3].abs().median()


mixed = add_labels(build_daily(raw[raw.Variety != "White"]))
other = add_labels(build_daily(raw[raw.Variety == "Other"]))

for name, d in [("MIXED (median of all varieties)", mixed),
                ("OTHER only", other)]:
    print(f"\n=== {name} ===")
    print("Rows:", len(d))
    print("Median absolute day-to-day change:", round(noise(d), 4))
    print("Crash rate 14d:", round(d.crash_14d.astype(float).mean(), 3),
          "| 28d:", round(d.crash_28d.astype(float).mean(), 3))

print("\nOTHER only - trading days per year:")
print(other.groupby(["market", other.date.dt.year]).size()
           .unstack(0, fill_value=0).to_string())
print("\nOTHER only - crash_14d rate by year:")
print(other.groupby(other.date.dt.year).crash_14d.apply(
      lambda s: s.astype(float).mean()).round(2).to_string())

other.to_csv(ROOT / "data" / "onion_labeled_other.csv", index=False)
print("\nSaved data/onion_labeled_other.csv")