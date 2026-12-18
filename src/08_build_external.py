import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
files = sorted(str(p) for p in (ROOT / "data" / "raw").rglob("*.parquet"))
data = ds.dataset(files, format="parquet")

table = data.to_table(
    columns=["State", "Market", "Arrival_Date", "Modal_Price"],
    filter=(ds.field("Commodity") == "Onion")
    & (ds.field("Arrival_Date") >= dt.date(2015, 6, 1))
    & (ds.field("Arrival_Date") <= dt.date(2025, 11, 30)),
)
df = table.to_pandas()
df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])

# Remove the target markets, and obviously wrong prices (Rs/quintal)
core = "Lasalgaon|Pimpalgaon|Yeola|Nashik|Nasik|Niphad|Vinchur|Ahmednagar|Ahilyanagar|Saykheda"
df = df[~((df.State == "Maharashtra") & df.Market.str.contains(core, case=False))]
df = df[df.Modal_Price.between(50, 15000)]

state_daily = df.groupby(["State", "Arrival_Date"]).Modal_Price.median().unstack(0)
days = state_daily.loc["2016-01-01":].notna().sum().sort_values(ascending=False)
print("Trading days per state since 2016 (top 15):")
print(days.head(15).to_string())

keep = days[days >= 1500].index.tolist()
print("\nStates kept (1500+ days):", keep)

full_range = pd.date_range("2015-06-01", "2025-11-30", freq="D")
wide = state_daily[keep].reindex(full_range).ffill(limit=3)  # past values only

feats = pd.DataFrame(index=full_range)
chg7 = wide / wide.shift(7) - 1
chg30 = wide / wide.shift(30) - 1
vs_ma30 = wide / wide.rolling(30, min_periods=10).mean() - 1
for s in keep:
    slug = s.replace(" ", "_").replace("&", "and")
    feats[f"ext_{slug}_chg7"] = chg7[s]
    feats[f"ext_{slug}_chg30"] = chg30[s]
    feats[f"ext_{slug}_vs_ma30"] = vs_ma30[s]
feats["ext_med_chg7"] = chg7.median(axis=1)
feats["ext_med_chg30"] = chg30.median(axis=1)
feats["ext_nat_price"] = wide.median(axis=1)

feats = feats.rename_axis("date").reset_index()
feats.to_csv(ROOT / "data" / "onion_external.csv", index=False)
print("\nFeatures created:", feats.shape[1] - 1)
print("Share missing since 2016 (highest 8):")
print(feats[feats.date >= "2016-01-01"].isna().mean().sort_values(
    ascending=False).head(8).round(2).to_string())
print("Saved data/onion_external.csv")