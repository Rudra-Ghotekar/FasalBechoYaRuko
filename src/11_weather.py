from pathlib import Path
import time
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PLACES = {"Lasalgaon": (20.15, 74.24),
          "Pimpalgaon": (20.17, 73.98),
          "Yeola": (20.04, 74.49)}
URL = "https://archive-api.open-meteo.com/v1/archive"

frames = []
for name, (lat, lon) in PLACES.items():
    r = requests.get(URL, params={
        "latitude": lat, "longitude": lon,
        "start_date": "2015-01-01", "end_date": "2025-11-30",
        "daily": "temperature_2m_max,temperature_2m_min,"
                 "temperature_2m_mean,precipitation_sum",
        "timezone": "Asia/Kolkata"}, timeout=120)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
    d["place"] = name
    frames.append(d)
    print(name, "rows:", len(d))
    time.sleep(2)

w = pd.concat(frames)
w["date"] = pd.to_datetime(w["date"])
daily = w.groupby("date").agg(
    rain=("precipitation_sum", "mean"),
    tmax=("temperature_2m_max", "mean"),
    tmin=("temperature_2m_min", "mean"),
    tmean=("temperature_2m_mean", "mean")).sort_index()
daily.to_csv(ROOT / "data" / "weather_daily.csv")

# Features use only observations up to and including each date
f = pd.DataFrame(index=daily.index)
for n in (7, 14, 30, 60):
    f[f"wx_rain_{n}d"] = daily.rain.rolling(n, min_periods=n).sum()
for n in (7, 30):
    f[f"wx_tmean_{n}d"] = daily.tmean.rolling(n, min_periods=n).mean()
f["wx_tmax_7d"] = daily.tmax.rolling(7, min_periods=7).mean()
f.rename_axis("date").reset_index().to_csv(
    ROOT / "data" / "weather_features.csv", index=False)

print("\nDate range:", daily.index.min().date(), "to", daily.index.max().date())
print("Missing values in daily weather:\n", daily.isna().sum().to_string())
print("Saved data/weather_features.csv")