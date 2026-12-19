from pathlib import Path
import io
import re
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "data" / "arrivals"

frames = []
for p in sorted(folder.iterdir()):
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.lower().endswith(".csv"):
                    frames.append(pd.read_csv(io.BytesIO(z.read(name))).assign(src=name))
    elif p.suffix.lower() == ".csv":
        frames.append(pd.read_csv(p).assign(src=p.name))
if not frames:
    raise SystemExit("data/arrivals me koi ZIP ya CSV nahi mili")

raw = pd.concat(frames, ignore_index=True)
print("Files read:", len(frames), "| Raw rows:", len(raw))
print("Columns:", list(raw.columns))
print("\nFirst 5 RAW rows:")
print(raw.head().to_string())

raw["date"] = pd.to_datetime(raw["t"], errors="coerce")
print("\nUnparseable dates:", raw.date.isna().sum())
raw = raw.dropna(subset=["date"])
raw = raw[raw.cmdty.astype(str).str.contains("Onion", case=False)]
raw["qty"] = pd.to_numeric(raw["qty"], errors="coerce")


def fix_name(s):
    s = re.sub(r"\s*\(\s*", " (", str(s).strip())
    return re.sub(r"\s+", " ", s)


raw["market"] = raw.market_name.map(fix_name)
print("\nDate range:", raw.date.min().date(), "to", raw.date.max().date())
print("Markets in file:", sorted(raw.market.unique()))

before = len(raw)
raw = raw.drop_duplicates(subset=["market", "date", "qty"])
print("\nExact duplicates removed:", before - len(raw))
dup = raw.duplicated(subset=["market", "date"], keep=False).sum()
print("Rows still sharing market+date with different qty:", dup)

MARKETS = ["Lasalgaon", "Lasalgaon (Niphad)", "Lasalgaon (Vinchur)",
           "Pimpalgaon", "Pimpalgaon Baswant (Saykheda)", "Yeola"]
arr = (raw[raw.market.isin(MARKETS)]
       .groupby(["market", "date"], as_index=False).qty.max()  # provisional rule
       .rename(columns={"qty": "arrivals_t"}))
arr = arr[arr.arrivals_t >= 0].sort_values(["market", "date"])

print("\nArrival days per year:")
print(arr.groupby(["market", arr.date.dt.year]).size()
         .unstack(0, fill_value=0).to_string())
print("\nArrivals_t summary per market:")
print(arr.groupby("market").arrivals_t.describe().round(1).to_string())
print("Zero-arrival rows:", (arr.arrivals_t == 0).sum())

prices = pd.read_csv(ROOT / "data" / "onion_labeled_other.csv", parse_dates=["date"])
m = prices.merge(arr, on=["market", "date"], how="left")
print("\nShare of price days that have an arrivals value:")
print(m.groupby(m.date.dt.year).arrivals_t.apply(lambda s: s.notna().mean()).round(2).to_string())

arr.to_csv(ROOT / "data" / "arrivals_clean.csv", index=False)
print("\nSaved data/arrivals_clean.csv rows:", len(arr))