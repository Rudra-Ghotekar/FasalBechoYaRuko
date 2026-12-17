from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKETS = [
    "Lasalgaon", "Lasalgaon (Niphad)", "Lasalgaon (Vinchur)",
    "Pimpalgaon", "Pimpalgaon Baswant (Saykheda)", "Yeola", "Ahmednagar",
]

df = pd.read_csv(ROOT / "data" / "onion_maharashtra_raw.csv",
                 parse_dates=["Arrival_Date"])
df = df[df.Market.isin(MARKETS)
        & df.Arrival_Date.between("2015-01-01", "2025-11-30")]
print("Selected rows:", len(df))

print("\nVarieties by market:")
print(pd.crosstab(df.Market, df.Variety).T.to_string())

df = df.drop_duplicates()
valid = ((df.Modal_Price > 0) & (df.Min_Price <= df.Modal_Price)
         & (df.Modal_Price <= df.Max_Price))
print("\nInvalid price rows removed:", (~valid).sum())
df = df[valid & (df.Variety != "White")]

# One row per mandi per day
daily = (df.groupby(["District", "Market", "Arrival_Date"], as_index=False)
           .agg(min_price=("Min_Price", "min"),
                max_price=("Max_Price", "max"),
                modal_price=("Modal_Price", "median"),
                source_rows=("Modal_Price", "size"))
           .rename(columns={"Arrival_Date": "date"})
           .sort_values(["Market", "date"]))
daily.columns = daily.columns.str.lower()

print("\nTrading days per year:")
print(daily.groupby(["market", daily.date.dt.year]).size()
           .unstack(0, fill_value=0).to_string())

group = daily.groupby("market")
change = group.modal_price.pct_change()
gap = group.date.diff().dt.days
jumps = daily[(change.abs() > 0.5) & (gap <= 7)]
print("\nPrice jumps over 50%:", len(jumps))
jumps.to_csv(ROOT / "data" / "price_jumps.csv", index=False)

daily.to_csv(ROOT / "data" / "onion_clean.csv", index=False)
print("Saved rows:", len(daily))