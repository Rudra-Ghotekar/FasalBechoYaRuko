"""Farmer decision engine: Sell now vs Wait vs Sell in another mandi.
Pure Python (no ML, no Django) so it can be unit-tested and reused in Django.
It NEVER guarantees profit: every number is an estimate from historical patterns."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Policy constants = design choices (not learned from data). Review and justify in report.
POLICY = {
    "margin_pct": 0.05,        # waiting must beat the best sell-now option by 5% to count
    "bad_case_loss_pct": 0.15,  # severe-crash loss vs best sell-now that triggers extra caution
    "hedge_fraction_now": {"High": 0.7, "Medium": 0.5, "Low": 0.3},
}
# Observed crash frequency by risk band in our 2021-2025 walk-forward test (step 15)
BAND_FACTS = {14: {"High": 0.51, "Medium": 0.26, "Low": 0.05},
              28: {"High": 0.48, "Medium": 0.25, "Low": 0.07}}


@dataclass
class FarmerInputs:
    quantity_qtl: float
    current_price: float                 # Rs per quintal at the current mandi
    horizon_days: int = 14               # 14 or 28 (how long the farmer would wait)
    transport_current_per_qtl: float = 0.0
    fee_pct: float = 0.0                 # commission + market fee + other selling cost, % of sale value
    storage_cost_per_qtl_per_day: float = 0.0
    spoilage_pct: float = 0.0            # TOTAL % of quantity lost over the whole waiting period
    alt_price: Optional[float] = None    # modal price in the other mandi
    transport_alt_per_qtl: float = 0.0
    transit_loss_pct: float = 0.0        # % lost on the way to the other mandi
    can_wait: bool = True                # farmer can afford to store / wait
    buyer_available: bool = True         # buyer available at current mandi today


@dataclass
class RiskInfo:
    crash_prob: float
    band: str                            # "Low" | "Medium" | "High"


def load_scenario_stats(path):
    return json.loads(Path(path).read_text())


def sale_net(qty, price, transport_per_qtl, fee_pct, loss_pct=0.0):
    """Net money from selling: sold quantity x price x (1 - fee) - transport on all quantity."""
    return qty * (1 - loss_pct / 100) * price * (1 - fee_pct / 100) - qty * transport_per_qtl


def evaluate(f: FarmerInputs, risk: RiskInfo, stats: dict):
    s = stats[str(f.horizon_days)]
    rc, rs, rn = s["ratio_crash_median"], s["ratio_crash_p10"], s["ratio_nocrash_median"]
    p, P = risk.crash_prob, f.current_price

    def wait_net(price_ratio):
        qty = f.quantity_qtl * (1 - f.spoilage_pct / 100)
        return (qty * P * price_ratio * (1 - f.fee_pct / 100)
                - f.quantity_qtl * f.transport_current_per_qtl
                - f.quantity_qtl * f.storage_cost_per_qtl_per_day * f.horizon_days)

    exp_ratio = p * rc + (1 - p) * rn
    options = {
        "sell_now": {"net": sale_net(f.quantity_qtl, P, f.transport_current_per_qtl, f.fee_pct)},
        "wait": {"net": wait_net(exp_ratio), "expected_price": P * exp_ratio,
                 "net_if_no_crash": wait_net(rn), "net_if_crash": wait_net(rc),
                 "net_if_severe_crash": wait_net(rs)},
    }
    if f.alt_price:
        options["other_mandi"] = {"net": sale_net(
            f.quantity_qtl, f.alt_price, f.transport_alt_per_qtl, f.fee_pct, f.transit_loss_pct)}

    now_keys = []
    if f.buyer_available:
        now_keys.append("sell_now")
    if "other_mandi" in options:
        now_keys.append("other_mandi")
    best_now_key = max(now_keys, key=lambda k: options[k]["net"]) if now_keys else None
    best_now = options[best_now_key]["net"] if best_now_key else 0.0
    margin = POLICY["margin_pct"] * abs(best_now)
    gain_wait = options["wait"]["net"] - best_now
    severe_extra_loss = best_now - options["wait"]["net_if_severe_crash"]

    warnings = []
    if not f.buyer_available:
        warnings.append("No buyer at the current mandi today, so selling there now is not counted.")
    if risk.band == "High" or severe_extra_loss > POLICY["bad_case_loss_pct"] * abs(best_now):
        warnings.append("In a severe price fall, waiting could cost much more than selling now.")

    if best_now_key is None:
        code, frac = "WAIT", 0.0
        warnings.append("No selling option available now: only waiting is possible.")
    elif not f.can_wait:
        code, frac = ("SELL_OTHER_MANDI" if best_now_key == "other_mandi" else "SELL_NOW"), 1.0
    elif risk.band == "High":
        code, frac = ("SELL_NOW", 1.0) if gain_wait <= margin else ("SELL_PART", POLICY["hedge_fraction_now"]["High"])
    elif risk.band == "Medium":
        if gain_wait > margin:
            code, frac = "SELL_PART", POLICY["hedge_fraction_now"]["Medium"]
        elif gain_wait >= -margin:
            code, frac = "SELL_PART", POLICY["hedge_fraction_now"]["High"]
        else:
            code, frac = "SELL_NOW", 1.0
    else:  # Low
        code, frac = ("WAIT", 0.0) if gain_wait > margin else ("SELL_NOW", 1.0)
    if code == "SELL_NOW" and best_now_key == "other_mandi":
        code = "SELL_OTHER_MANDI"

    split = None
    if code == "SELL_PART":
        split = {"sell_fraction_now": frac,
                 "net_expected": frac * best_now + (1 - frac) * options["wait"]["net"],
                 "net_if_severe_crash": frac * best_now + (1 - frac) * options["wait"]["net_if_severe_crash"]}

    freq = BAND_FACTS.get(f.horizon_days, {}).get(risk.band)
    note = (f"In our 2021-2025 tests, days rated {risk.band} were followed by a 15%+ price fall "
            f"about {freq:.0%} of the time. This is an estimate, not a guarantee.") if freq is not None else ""
    return {"options": options, "best_sell_now_option": best_now_key,
            "gain_from_waiting_expected": gain_wait,
            "recommendation": {"code": code, "sell_fraction_now": frac, "split_plan": split},
            "risk": {"crash_prob": p, "band": risk.band, "historical_note": note},
            "warnings": warnings,
            "assumptions": {"expected_price_ratio": exp_ratio, **s}}
