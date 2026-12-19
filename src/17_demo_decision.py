"""Step 17: demo of the decision engine on the latest historical model output.
ALL farmer inputs below are DEMO values, not real costs. Change them to test.
Needs data/latest_predictions.csv (step 16) and models/scenario_stats.json (step 17a)."""
from pathlib import Path

import pandas as pd

from decision_engine import FarmerInputs, RiskInfo, evaluate, load_scenario_stats

ROOT = Path(__file__).resolve().parents[1]
preds = pd.read_csv(ROOT / "data" / "latest_predictions.csv", parse_dates=["date"])
stats = load_scenario_stats(ROOT / "models" / "scenario_stats.json")

HORIZON = 14
MANDI, ALT_MANDI = "Lasalgaon", "Pimpalgaon"
row = preds[(preds.market == MANDI) & (preds.horizon_days == HORIZON)].iloc[0]
alt = preds[(preds.market == ALT_MANDI) & (preds.horizon_days == HORIZON)].iloc[0]

farmer = FarmerInputs(            # DEMO VALUES
    quantity_qtl=100, current_price=row.modal_price, horizon_days=HORIZON,
    transport_current_per_qtl=30, fee_pct=3,
    storage_cost_per_qtl_per_day=1.0, spoilage_pct=6,
    alt_price=alt.modal_price, transport_alt_per_qtl=60, transit_loss_pct=1,
    can_wait=True, buyer_available=True)
risk = RiskInfo(crash_prob=float(row.p_blend), band=str(row.band))

res = evaluate(farmer, risk, stats)
print(f"HISTORICAL DEMO | mandi {MANDI} | data date {row.date.date()} | horizon {HORIZON} days")
print(f"Crash probability {risk.crash_prob:.0%} -> band {risk.band}")
print(res["risk"]["historical_note"], "\n")
for name, o in res["options"].items():
    print(f"{name:12s} expected net Rs {o['net']:>10,.0f}")
w = res["options"]["wait"]
print(f"\nIf you wait: no crash Rs {w['net_if_no_crash']:,.0f} | crash Rs {w['net_if_crash']:,.0f} "
      f"| severe crash Rs {w['net_if_severe_crash']:,.0f}")
print(f"Expected gain from waiting vs best sell-now option: Rs {res['gain_from_waiting_expected']:,.0f}")
print("\nRECOMMENDATION:", res["recommendation"])
for msg in res["warnings"]:
    print("WARNING:", msg)
print("\n(All farmer inputs are DEMO values. Not a guarantee of price or profit.)")
