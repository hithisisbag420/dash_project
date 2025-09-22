# Allowed libraries: numpy + standard library
from typing import List, Dict, Any
import json
from pathlib import Path
from datetime import date, timedelta
import numpy as np

def data_generator(seed: int = 42, path_to_data: str = "data.json") -> str:
    rng = np.random.default_rng(seed)

    # Helper functions
    def iso(d: date) -> str:
        return d.isoformat()

    def renorm_to_one(arr: np.ndarray) -> np.ndarray:
        total = float(arr.sum())
        if total == 0:
            arr = np.ones_like(arr) / len(arr)
            return arr
        arr = arr / total
        s = float(arr[:-1].sum())
        arr[-1] = max(0.0, 1.0 - s)
        return arr

    def dirichlet_from_base(base: np.ndarray, concentration: float = 10.0) -> np.ndarray:
        alpha = np.clip(base * concentration, 1e-3, None)
        w = rng.dirichlet(alpha)
        return renorm_to_one(w)

    def gaussian_segment_shares(mu: float, sigma: float = 1.0) -> np.ndarray:
        xs = np.arange(1, 6)
        w = np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
        return renorm_to_one(w)

    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    # Constants
    years = list(range(2024, 2030))
    countries_market = ["US", "CA", "NA"]
    last_updated = date(2025, 1, 15)

    # -------------------------
    # Market Yearly Spend
    # -------------------------
    market_yearly_spend: List[Dict[str, Any]] = []
    us_units_path = np.linspace(1200, 9000, num=len(years))
    us_price_path = np.linspace(420_000, 340_000, num=len(years))
    ca_units_path = np.linspace(200, 1500, num=len(years))
    ca_price_path = np.linspace(430_000, 360_000, num=len(years))

    def add_market_row(y: int, country: str, units: float, price: float, forecast: bool):
        units_i = int(round(units))
        price_i = clamp(price, 200_000.0, 550_000.0)
        spend_mn = clamp(units_i * price_i / 1_000_000.0, 50.0, 5000.0)
        market_yearly_spend.append({
            "year": int(y),
            "country": country,
            "spend": round(spend_mn, 2),
            "units_procured": units_i,
            "avg_price_per_bus_usd": round(price_i, 2),
            "forecast_flag": forecast,
            "source_version": "market_v1.0",
            "last_updated": iso(last_updated),
        })

    for idx, y in enumerate(years):
        forecast = y >= 2026
        add_market_row(y, "US", us_units_path[idx], us_price_path[idx], forecast)
        add_market_row(y, "CA", ca_units_path[idx], ca_price_path[idx], forecast)
        # NA roll-up
        us_row = market_yearly_spend[-2]
        ca_row = market_yearly_spend[-1]
        na_units = us_row["units_procured"] + ca_row["units_procured"]
        na_price = (us_row["avg_price_per_bus_usd"] * us_row["units_procured"] +
                    ca_row["avg_price_per_bus_usd"] * ca_row["units_procured"]) / na_units
        add_market_row(y, "NA", na_units, na_price, forecast)

    # -------------------------
    # Purchase Criteria (weights per segment-year)
    # -------------------------
    criteria_names = [
        "Total Cost of Ownership",
        "Charging Infrastructure Readiness",
        "Safety Features",
        "Brand Reliability",
        "After‑sales Service",
    ]
    base_prefs = {
        1: np.array([0.15, 0.25, 0.22, 0.20, 0.18]),
        2: np.array([0.20, 0.23, 0.20, 0.18, 0.19]),
        3: np.array([0.24, 0.21, 0.19, 0.16, 0.20]),
        4: np.array([0.28, 0.18, 0.18, 0.14, 0.22]),
        5: np.array([0.32, 0.14, 0.17, 0.12, 0.25]),
    }
    segment_criteria_weight: List[Dict[str, Any]] = []
    for y in years:
        t = y - 2024
        for sid in range(1, 6):
            base = base_prefs[sid].copy()
            w = base * (1 + np.random.normal(0, 0.02, size=5))
            w = renorm_to_one(w)
            for cid in range(1, 6):
                segment_criteria_weight.append({
                    "segment_id": sid,
                    "criterion_id": cid,
                    "effective_year": y,
                    "weight": float(round(w[cid - 1], 6)),
                    "sample_size": int(100 + np.random.randint(0, 50)),
                    "method": "mean",
                    "source_version": "agg_v1.0",
                    "last_updated": iso(last_updated),
                })

    # -------------------------
    # Price Sensitivity Drivers
    # -------------------------
    dim_price_sensitivity_driver = [
        {"driver_id": 1, "driver_name": "Tight municipal budgets", "directionality": "increases_sensitivity"},
        {"driver_id": 2, "driver_name": "Availability of incentives/rebates", "directionality": "decreases_sensitivity"},
        {"driver_id": 3, "driver_name": "Perceived product differentiation", "directionality": "context_dependent"},
    ]
    price_sensitivity_impact: List[Dict[str, Any]] = []
    for y in years:
        t = y - 2024
        for country in ["US","CA","NA"]:
            for did in [1,2,3]:
                val = float(np.clip(np.random.normal(0, 0.1), -1, 1))
                price_sensitivity_impact.append({
                    "driver_id": did,
                    "year": y,
                    "country": country,
                    "impact_index": round(val,3),
                    "confidence": round(float(np.clip(np.random.normal(0.75,0.05),0,1)),3)
                })

    # -------------------------
    # Adoption Curve
    # -------------------------
    adoption_curve_share: List[Dict[str, Any]] = []
    for y in years:
        t = y - 2024
        for country in ["US","CA","NA"]:
            mu = 2.0 + 0.4*t
            dist_shares = gaussian_segment_shares(mu)
            for sid in range(1,6):
                adoption_curve_share.append({
                    "year": y,
                    "country": country,
                    "segment_id": sid,
                    "share": float(round(dist_shares[sid-1],6))
                })

    # -------------------------
    # Momentum (dummy)
    # -------------------------
    momentum = {"value": int(np.random.uniform(30,90)), "label": "High"}

    # -------------------------
    # Assemble final JSON with dashboard-compatible keys
    # -------------------------
    data = {
        "market_size": market_yearly_spend,
        "criteria_weights": segment_criteria_weight,
        "price_impact": price_sensitivity_impact,
        "price_drivers": dim_price_sensitivity_driver,
        "adoption_curve": adoption_curve_share,
        "momentum": momentum
    }

    path = Path(path_to_data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return str(path)


if __name__ == "__main__":
    path = data_generator(seed=42, path_to_data="data.json")
    print(f"✅ Data generated at: {path}")
