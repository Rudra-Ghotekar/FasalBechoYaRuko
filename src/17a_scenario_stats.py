"""Step 17a: how big were price moves after a crash / no-crash? (history, per horizon)
Needs data/onion_labeled_other.csv (step 4b). Writes models/scenario_stats.json
These ratios = future_price / current_price, used by the decision engine."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "onion_labeled_other.csv", parse_dates=["date"])
df = df[df.date >= "2016-01-01"]
stats = {}
for h in (14, 28):
    d = df[df[f"price_{h}d"].notna()].copy()
    d["ratio"] = d[f"price_{h}d"] / d.modal_price
    crash = d[d[f"crash_{h}d"] == 1].ratio
    calm = d[d[f"crash_{h}d"] == 0].ratio
    stats[str(h)] = {
        "ratio_crash_median": round(float(crash.median()), 4),
        "ratio_crash_p10": round(float(crash.quantile(0.10)), 4),
        "ratio_nocrash_median": round(float(calm.median()), 4),
        "n_crash": int(len(crash)), "n_nocrash": int(len(calm)),
        "period": f"{d.date.min().date()} to {d.date.max().date()}",
    }
    print(f"\n{h}-day horizon (future price / current price):")
    print(f"  crash rows {len(crash)}: median {crash.median():.3f}, "
          f"severe (10th pct) {crash.quantile(0.10):.3f}")
    print(f"  no-crash rows {len(calm)}: median {calm.median():.3f}")
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "models" / "scenario_stats.json").write_text(json.dumps(stats, indent=2))
print("\nSaved models/scenario_stats.json")
