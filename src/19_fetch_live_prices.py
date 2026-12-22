"""Step 19: fetch the LATEST onion prices for Maharashtra from data.gov.in (Agmarknet)
and append them to data/live/onion_live.csv. Run once a day (the API gives the latest day only).
Setup: free key from https://data.gov.in (My Account -> Generate Key), then in the project root:
    "DATA_GOV_API_KEY=your_key_here" | Out-File -Encoding ascii .env
(.env is in .gitignore, so the key is never pushed.)"""
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
LIVE = ROOT / "data" / "live"
LIVE.mkdir(parents=True, exist_ok=True)
NEED = ["state", "district", "market", "commodity", "variety", "grade",
        "arrival_date", "min_price", "max_price", "modal_price"]
# The API's filter field names differ between data.gov.in resources, so try a few
FILTERS = [
    {"filters[state.keyword]": "Maharashtra", "filters[commodity]": "Onion"},
    {"filters[state]": "Maharashtra", "filters[commodity]": "Onion"},
    {"filters[state.keyword]": "Maharashtra", "filters[commodity.keyword]": "Onion"},
]


def read_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("DATA_GOV_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("DATA_GOV_API_KEY")


def get_json(key, params, tries=3, timeout=(15, 180)):
    """One API call with retries. data.gov.in is often slow, so we wait longer and retry."""
    for i in range(1, tries + 1):
        try:
            r = requests.get(URL, params={"api-key": key, "format": "json", **params}, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}: {r.text[:150]}".replace(key, "***"))
            if r.status_code in (401, 403):
                raise SystemExit("API key rejected (401/403). Key dobara check karo.")
        except requests.exceptions.RequestException as e:
            print(f"  attempt {i}/{tries} failed: {type(e).__name__}")
        time.sleep(5 * i)
    return None


def fetch_all(key):
    # Last variant has no filter (heavier), used only if filtered requests do not work
    for flt in FILTERS + [{}]:
        label = flt or "no filter (all states, filtered locally)"
        print("Trying:", label)
        probe = get_json(key, {"limit": 5, "offset": 0, **flt}, tries=2)
        if not probe or not probe.get("records"):
            continue
        print(f"  probe OK, total records for this query: {probe.get('total')}")
        limit = 200 if flt else 1000
        rows, offset = [], 0
        for _ in range(80):  # safety cap on pages
            js = get_json(key, {"limit": limit, "offset": offset, **flt})
            if js is None:
                print("  A page failed after retries; keeping what we already have.")
                break
            recs = js.get("records", [])
            rows += recs
            offset += len(recs)
            if not recs or offset >= int(js.get("total", 0) or 0):
                break
            time.sleep(1)
        if rows:
            return rows
    return []


def normalize(rows):
    df = pd.DataFrame(rows)
    df.columns = [c.lower().replace("_x0020_", "_") for c in df.columns]
    missing = [c for c in NEED if c not in df.columns]
    if missing:
        raise SystemExit(f"Unexpected columns. Missing {missing}. Got: {list(df.columns)}")
    df = df[NEED].copy()
    df["date"] = pd.to_datetime(df.arrival_date, dayfirst=True, errors="coerce")
    for c in ("min_price", "max_price", "modal_price"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df.commodity.str.contains("onion", case=False, na=False)
            & df.state.str.contains("maharashtra", case=False, na=False)]
    return df.drop(columns="arrival_date").dropna(subset=["date", "modal_price"])


def main():
    key = read_key()
    if not key:
        raise SystemExit("DATA_GOV_API_KEY nahi mili. .env file banao (file ke upar docstring dekho).")
    rows = fetch_all(key)
    if not rows:
        raise SystemExit("API se koi onion record nahi aaya. Upar ka HTTP message paste karo.")
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    (LIVE / f"raw_{stamp}.json").write_text(json.dumps(rows), encoding="utf-8")
    new = normalize(rows)

    f = LIVE / "onion_live.csv"
    old = pd.read_csv(f, parse_dates=["date"]) if f.exists() else pd.DataFrame()
    allr = pd.concat([old, new], ignore_index=True).drop_duplicates(
        subset=["market", "variety", "grade", "date", "min_price", "max_price", "modal_price"])
    allr.sort_values(["market", "date"]).to_csv(f, index=False)

    print(f"\nRecords from API: {len(rows)} | Maharashtra onion rows: {len(new)}")
    print("Price dates in this fetch:", new.date.min().date(), "to", new.date.max().date())
    print(f"onion_live.csv now has {len(allr)} rows on {allr.date.nunique()} distinct dates")
    print("\nVariety values:\n", new.variety.value_counts().head(10).to_string())
    pat = "Lasalgaon|Pimpalgaon|Yeola|Nashik|Niphad|Vinchur|Saykheda"
    ours = new[new.market.str.contains(pat, case=False, na=False)]
    print("\nOur Nashik-area markets in this fetch:")
    print(ours[["market", "variety", "grade", "date", "min_price", "modal_price", "max_price"]]
          .sort_values(["market", "date"]).to_string(index=False) if len(ours)
          else "none found. All Maharashtra markets seen:\n" + ", ".join(sorted(new.market.unique())))


if __name__ == "__main__":
    main()