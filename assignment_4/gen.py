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
        # Make sure arr sums exactly to 1.0 by adjusting the last element
        total = float(arr.sum())
        if total == 0:
            # fallback uniform
            arr = np.ones_like(arr) / len(arr)
            return arr
        arr = arr / total
        # adjust last for numerical precision
        s = float(arr[:-1].sum())
        arr[-1] = max(0.0, 1.0 - s)
        return arr

    def dirichlet_from_base(base: np.ndarray, concentration: float = 10.0) -> np.ndarray:
        alpha = np.clip(base * concentration, 1e-3, None)
        w = rng.dirichlet(alpha)
        return renorm_to_one(w)

    def gaussian_segment_shares(mu: float, sigma: float = 1.0) -> np.ndarray:
        # segments are indexed 1..5
        xs = np.arange(1, 6)
        w = np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
        return renorm_to_one(w)

    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    # Constants
    years = list(range(2024, 2029 + 1))

    countries_market = ["US", "CA", "NA"]
    
    last_updated = date(2025, 1, 15)

    last_updated = date(2025, 1, 15)

    # Dimension: Adoption Segment
    segs = [
        (1, "Innovators", "First to try new tech; accept higher risk and complexity.", 1),
        (2, "Early Adopters", "Visionaries who seek strategic advantage; influence others.", 2),
        (3, "Early Majority", "Pragmatists; need proven benefits and references.", 3),
        (4, "Late Majority", "Conservatives; adopt when it is the de facto standard.", 4),
        (5, "Laggards", "Skeptics; adopt only when unavoidable.", 5),
    ]
    dim_adoption_segment: List[Dict[str, Any]] = []
    for sid, name, desc, order_idx in segs:
        dim_adoption_segment.append({
            "segment_id": int(sid),
            "segment_name": name,
            "description": desc,
            "order_index": int(order_idx),
        })

    # Dimension: Purchase Criteria (5 criteria)
    criteria_names = [
        "Total Cost of Ownership",
        "Charging Infrastructure Readiness",
        "Safety Features",
        "Brand Reliability",
        "After‑sales Service",
    ]
    dim_purchase_criteria: List[Dict[str, Any]] = []
    for i, cname in enumerate(criteria_names, start=1):
        dim_purchase_criteria.append({
            "criterion_id": int(i),
            "criterion_name": cname,
            "description": f"Importance of {cname.lower()} in procurement decision.",
            "unit_of_measure": "index_0_100",
        })

    # Dimension: Price Sensitivity Drivers
    drivers = [
        (1, "Tight municipal budgets", "Budget constraints increase sensitivity to upfront price.", "increases_sensitivity"),
        (2, "Availability of incentives/rebates", "External funding offsets price; reduces sensitivity.", "decreases_sensitivity"),
        (3, "Perceived product differentiation", "Unique features can shift focus away from price.", "context_dependent"),
    ]
    dim_price_sensitivity_driver: List[Dict[str, Any]] = []
    for did, dname, ddesc, dirn in drivers:
        dim_price_sensitivity_driver.append({
            "driver_id": int(did),
            "driver_name": dname,
            "description": ddesc,
            "directionality": dirn,
        })

    # Dimension: Districts
    us_states = [
        "AL","AZ","CA","CO","CT","FL","GA","IL","MA","MD","MI","MN","NC","NJ","NY","OH","OR","PA","TX","VA","WA","WI"
    ]
    ca_provinces = ["AB","BC","MB","NB","NL","NS","ON","PE","QC","SK"]

    n_districts = 300
    dim_district: List[Dict[str, Any]] = []
    for i in range(1, n_districts + 1):
        country = "US" if rng.random() < 0.85 else "CA"
        if country == "US":
            state = rng.choice(us_states)
        else:
            state = rng.choice(ca_provinces)
        urbanicity = rng.choice(["Urban", "Suburban", "Rural"], p=[0.3, 0.4, 0.3])
        # Fleet size: log-normal for heavy tail, then clamp
        fleet = int(clamp(int(rng.lognormal(mean=4.2, sigma=0.7)), 1, 2000))
        # Per-bus annual cost in millions (0.05–0.15)
        per_bus_mn = rng.uniform(0.05, 0.15)
        budget_mn = clamp(fleet * per_bus_mn, 0.1, 500.0)
        district_id = f"D{i:05d}"
        dim_district.append({
            "district_id": district_id,
            "district_name": f"District {i} ({state})",
            "country": country,
            "state_province": state,
            "urbanicity": urbanicity,
            "fleet_size": int(fleet),
            "annual_transport_budget_usd_mn": round(budget_mn, 3),
        })

    # Market yearly spend (US, CA, NA). NA is roll-up of US+CA
    market_yearly_spend: List[Dict[str, Any]] = []
    # Design trajectories
    # US units grow 1200 -> 9000; price declines 420k -> 340k
    us_units_path = np.linspace(1200, 9000, num=len(years))
    us_price_path = np.linspace(420_000, 340_000, num=len(years))
    # CA units 200 -> 1500; price 430k -> 360k
    ca_units_path = np.linspace(200, 1500, num=len(years))
    ca_price_path = np.linspace(430_000, 360_000, num=len(years))

    def add_market_row(y: int, country: str, units: float, price: float, forecast: bool):
        units_i = int(round(units))
        price_i = clamp(price, 200_000.0, 550_000.0)
        spend_mn = clamp(units_i * price_i / 1_000_000.0, 50.0, 5000.0)
        market_yearly_spend.append({
            "year": int(y),
            "country": country,
            "procurement_spend_usd_mn": round(spend_mn, 2),
            "units_procured": int(units_i),
            "avg_price_per_bus_usd": round(price_i, 2),
            "forecast_flag": bool(forecast),
            "source_version": "market_v1.0",
            "last_updated": iso(last_updated),
        })

    for idx, y in enumerate(years):
        forecast = y >= 2026
        # US
        add_market_row(y, "US", us_units_path[idx], us_price_path[idx], forecast)
        # CA
        add_market_row(y, "CA", ca_units_path[idx], ca_price_path[idx], forecast)
        # NA as roll-up
        us_row = market_yearly_spend[-2]
        ca_row = market_yearly_spend[-1]
        na_units = us_row["units_procured"] + ca_row["units_procured"]
        # Weighted average price
        if na_units > 0:
            na_price = (
                us_row["avg_price_per_bus_usd"] * us_row["units_procured"]
                + ca_row["avg_price_per_bus_usd"] * ca_row["units_procured"]
            ) / na_units
        else:
            na_price = (us_row["avg_price_per_bus_usd"] + ca_row["avg_price_per_bus_usd"]) / 2.0
        add_market_row(y, "NA", na_units, na_price, forecast)

    # Survey responses
    n_surveys = 200
    chosen_idx = rng.choice(np.arange(n_districts), size=n_surveys, replace=False)

    # Base preferences per segment for 5 criteria (TCO, Charging, Safety, Brand, After-sales)
    base_prefs = {
        1: np.array([0.15, 0.25, 0.22, 0.20, 0.18]),  # Innovators
        2: np.array([0.20, 0.23, 0.20, 0.18, 0.19]),  # Early Adopters
        3: np.array([0.24, 0.21, 0.19, 0.16, 0.20]),  # Early Majority
        4: np.array([0.28, 0.18, 0.18, 0.14, 0.22]),  # Late Majority
        5: np.array([0.32, 0.14, 0.17, 0.12, 0.25]),  # Laggards
    }
    avg_base_pref = renorm_to_one(sum(base_prefs.values()) / len(base_prefs))

    # Survey date range
    start_date = date(2024, 1, 1)
    end_date = date(2025, 6, 30)
    days_range = (end_date - start_date).days

    survey_response: List[Dict[str, Any]] = []
    survey_criteria_score: List[Dict[str, Any]] = []

    roles = ["Transportation Director", "Procurement", "Finance", "Superintendent", "Other"]
    role_p = [0.45, 0.18, 0.15, 0.12, 0.10]

    for i, didx in enumerate(chosen_idx, start=1):
        district = dim_district[int(didx)]
        survey_id = f"SURV-{i:06d}"

        # Segment self-identified (nullable)
        if rng.random() < 0.15:
            seg_id = None
        else:
            seg_id = int(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.17, 0.35, 0.27, 0.13]))

        # Survey date
        random_day = int(rng.integers(0, days_range + 1))
        sdate = start_date + timedelta(days=random_day)

        # Sample weight: log-normal around 1, capped 0.1..5
        sw = float(rng.lognormal(mean=0.0, sigma=0.35))
        sw = clamp(sw, 0.1, 5.0)

        survey_response.append({
            "survey_id": survey_id,
            "district_id": district["district_id"],
            "survey_date": iso(sdate),
            "segment_id": seg_id if seg_id is not None else None,
            "respondent_role": str(rng.choice(roles, p=role_p)),
            "sample_weight": round(sw, 3),
            "instrument_version": str(rng.choice(["v1.0", "v1.1"], p=[0.6, 0.4])),
        })

        # Criteria scores per survey
        if seg_id is not None:
            pref = base_prefs[int(seg_id)].copy()
        else:
            pref = avg_base_pref.copy()
        weights = dirichlet_from_base(pref, concentration=12.0)
        # Ensure exact sum to 1 by adjusting last
        weights = renorm_to_one(weights)

        # Importance score correlated with weights
        # map weight in [0,1] to approx [30,100] with noise
        raw_scores = 30.0 + 70.0 * weights + rng.normal(0.0, 8.0, size=5)
        raw_scores = np.clip(raw_scores, 0.0, 100.0)

        # Optional notes
        note_choices = ["", "N/A", "see comment", "budget constraints noted"]
        note_p = [0.78, 0.08, 0.08, 0.06]

        # Round weights but enforce sum exactly 1 by adjusting last element post-rounding
        rounded_w = np.round(weights, 6)
        rounded_w[:-1] = rounded_w[:-1]
        rounded_w[-1] = max(0.0, 1.0 - float(rounded_w[:-1].sum()))

        for cid in range(1, 6):
            survey_criteria_score.append({
                "survey_id": survey_id,
                "criterion_id": int(cid),
                "importance_score": round(float(raw_scores[cid - 1]), 1),
                "normalized_weight": float(rounded_w[cid - 1]),
                "notes": str(rng.choice(note_choices, p=note_p)),
            })

    # Segment criteria weights (aggregated) per segment-year
    segment_criteria_weight: List[Dict[str, Any]] = []
    for y in years:
        # Drift multipliers by year relative to 2024
        t = y - 2024
        mult = np.array([
            1.0 + 0.02 * t,  # TCO slightly up
            1.0 - 0.03 * t,  # Charging readiness importance declines
            1.0 - 0.005 * t, # Safety marginally down
            1.0 - 0.005 * t, # Brand marginally down
            1.0 + 0.005 * t, # After-sales slightly up
        ])
        for sid in range(1, 6):
            base = base_prefs[sid].copy()
            w = base * mult
            w = renorm_to_one(w)
            # sample size grows modestly with time, varies by segment
            samp = int(clamp(int(rng.normal(150 + 15 * t + 10 * sid, 30)), 20, 5000))
            method = str(rng.choice(["weighted_mean", "mean", "median"], p=[0.7, 0.2, 0.1]))
            for cid in range(1, 6):
                segment_criteria_weight.append({
                    "segment_id": int(sid),
                    "criterion_id": int(cid),
                    "effective_year": int(y),
                    "weight": float(round(w[cid - 1], 6)),
                    "sample_size": int(samp),
                    "method": method,
                    "source_version": "agg_v1.0",
                    "last_updated": iso(last_updated),
                })

    # Price sensitivity impact per driver-year-country (segment_id null)
    price_sensitivity_impact: List[Dict[str, Any]] = []
    for y in years:
        t = (y - 2024)
        for country in countries_market:
           for country in ["US", "CA", "NA"]:
            for did in [1, 2, 3]:
                if did == 1:
                    # Tight budgets -> positive impact
                    base = {"US": 0.30, "CA": 0.28, "NA": 0.29}[country]
                    trend = 0.005 * t  # slight strengthening
                    val = base + trend + float(rng.normal(0.0, 0.02))
                    confidence = clamp(0.70 + float(rng.normal(0.0, 0.03)), 0.55, 0.9)
                elif did == 2:
                    # Incentives -> negative impact, trending toward 0 as programs evolve
                    base = {"US": -0.35, "CA": -0.30, "NA": -0.33}[country]
                    trend = 0.02 * t  # magnitude reduces (less negative)
                    val = base + trend + float(rng.normal(0.0, 0.02))
                    confidence = clamp(0.80 + float(rng.normal(0.0, 0.03)), 0.6, 0.95)
                else:
                    # Differentiation -> near-zero, context dependent
                    val = float(rng.normal(0.0, 0.06))
                    confidence = clamp(0.55 + float(rng.normal(0.0, 0.05)), 0.4, 0.8)
                val = clamp(val, -1.0, 1.0)
                price_sensitivity_impact.append({
                    "driver_id": int(did),
                    "year": int(y),
                    "country": country,
                    "segment_id": None,
                    "impact_index": round(val, 3),
                    "confidence": round(float(confidence), 3),
                    "source_version": "impact_v1.0",
                    "last_updated": iso(last_updated),
                })

    # Adoption curve shares per year-country (segments 1..5 sum to 1)
    adoption_curve_share: List[Dict[str, Any]] = []
    for y in years:
        t = (y - 2024)
        for country in ["US", "CA", "NA"]:
            # Country-specific pace
            if country == "US":
                mu = 2.1 + 0.45 * t
            elif country == "CA":
                mu = 1.9 + 0.40 * t
            else:
                mu = 2.0 + 0.43 * t
            mu = float(np.clip(mu, 1.0, 5.0))
            dist_shares = gaussian_segment_shares(mu=mu, sigma=1.0)

            # Spend share tilt: earlier segments over-index on spend early, flatten over time
            base_factor = np.array([1.10, 1.05, 1.00, 0.95, 0.90])
            # flatten factor toward 1 by up to 60% by 2029
            flatten = min(t / 5.0, 1.0) * 0.6
            factor = 1.0 + (base_factor - 1.0) * (1.0 - flatten)
            spend_shares = renorm_to_one(dist_shares * factor)

            for sid in range(1, 6):
                adoption_curve_share.append({
                    "year": int(y),
                    "country": country,
                    "segment_id": int(sid),
                    "share_of_districts": float(round(dist_shares[sid - 1], 6)),
                    "share_of_procurement_spend": float(round(spend_shares[sid - 1], 6)),
                    "method": "modeled_from_market_criteria_and_drivers",
                    "source_version": "model_v1.0",
                    "last_updated": iso(last_updated),
                })

    # Assemble all tables
    data = {
        "market_yearly_spend": market_yearly_spend,
        "dim_adoption_segment": dim_adoption_segment,
        "dim_purchase_criteria": dim_purchase_criteria,
        "dim_price_sensitivity_driver": dim_price_sensitivity_driver,
        "dim_district": dim_district,
        "survey_response": survey_response,
        "survey_criteria_score": survey_criteria_score,
        "segment_criteria_weight": segment_criteria_weight,
        "price_sensitivity_impact": price_sensitivity_impact,
        "adoption_curve_share": adoption_curve_share,
    }

    # Save JSON
    path = Path(path_to_data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return str(path)
     

if __name__ == "__main__":
    path = data_generator(seed=42,
        path_to_data="data.json",  # output dataset filed
    )
    print(f"✅ Data generated at: {path}")