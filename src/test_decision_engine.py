"""Run: python src/test_decision_engine.py   (checks the money arithmetic by hand-made numbers)"""
from decision_engine import FarmerInputs, RiskInfo, evaluate, sale_net

STATS = {"14": {"ratio_crash_median": 0.80, "ratio_crash_p10": 0.60,
                "ratio_nocrash_median": 1.05}}
f = FarmerInputs(quantity_qtl=100, current_price=2000, horizon_days=14,
                 transport_current_per_qtl=20, fee_pct=5, storage_cost_per_qtl_per_day=2,
                 spoilage_pct=10, alt_price=2200, transport_alt_per_qtl=100, transit_loss_pct=2)
r = evaluate(f, RiskInfo(0.5, "High"), STATS)
o = r["options"]
assert abs(o["sell_now"]["net"] - 188000) < 1e-6, o["sell_now"]
assert abs(o["wait"]["net"] - 153375) < 1e-6, o["wait"]
assert abs(o["other_mandi"]["net"] - 194820) < 1e-6, o["other_mandi"]
assert r["best_sell_now_option"] == "other_mandi"
assert r["recommendation"]["code"] == "SELL_OTHER_MANDI", r["recommendation"]
assert abs(sale_net(10, 1000, 0, 0) - 10000) < 1e-9
# low risk + big expected rise -> wait; no buyer -> sell now not counted
low = evaluate(FarmerInputs(100, 2000, 14), RiskInfo(0.02, "Low"),
               {"14": {"ratio_crash_median": 0.8, "ratio_crash_p10": 0.6, "ratio_nocrash_median": 1.2}})
assert low["recommendation"]["code"] == "WAIT", low["recommendation"]
nb = evaluate(FarmerInputs(100, 2000, 14, buyer_available=False), RiskInfo(0.5, "High"), STATS)
assert nb["best_sell_now_option"] is None and nb["recommendation"]["code"] == "WAIT"
cant = evaluate(FarmerInputs(100, 2000, 14, can_wait=False), RiskInfo(0.02, "Low"), STATS)
assert cant["recommendation"]["code"] == "SELL_NOW"
print("All decision-engine checks passed")
