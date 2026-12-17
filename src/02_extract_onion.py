from pathlib import Path
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
files = sorted(str(p) for p in (ROOT / "data" / "raw").rglob("*.parquet"))
if not files:
    raise SystemExit("No parquet files found. Run 01_download_data.py first.")

data = ds.dataset(files, format="parquet")
onion = data.to_table(
    filter=(ds.field("State") == "Maharashtra") & (ds.field("Commodity") == "Onion")
).to_pandas()

onion.to_csv(ROOT / "data" / "onion_maharashtra_raw.csv", index=False)

print("Shape:", onion.shape)
print("Columns:", list(onion.columns))
print("Dates:", onion.Arrival_Date.min(), "to", onion.Arrival_Date.max())

summary = onion.groupby(["District", "Market"])["Arrival_Date"].agg(
    first="min", last="max", days="nunique"
)
summary.to_csv(ROOT / "data" / "market_summary.csv")

pattern = "Lasalgaon|Pimpalgaon|Nashik|Yeola|Ahmednagar|Ahilyanagar"
names = summary.index.get_level_values("Market")
print(summary[names.str.contains(pattern, case=False)].to_string())
print(onion.Variety.value_counts().head(10))