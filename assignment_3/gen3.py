import json
import random
import numpy as np
from pathlib import Path


def data_generator(seed: int, path_to_data: str) -> str:
    """
    Generate synthetic dataset for Electric School Bus Procurement Market (North America).
    Data covers:
      - Annual procurement spend (2024–2029, actual + forecast)
      - Purchase criteria & weights
      - Adoption segments & lifecycle
      - Price sensitivity drivers & impacts
    """

    random.seed(seed)
    np.random.seed(seed)

    # ---------------------------
    # 1. Market spend (2024–2029)
    # ---------------------------
    years = list(range(2024, 2030))
    base_spend = 200  # USD Mn in 2024
    growth_rate = 0.18  # ~18% CAGR assumption

    market_yearly_spend = []
    for i, year in enumerate(years):
        spend = base_spend * ((1 + growth_rate) ** i)
        market_yearly_spend.append({
            "year": year,
            "country": "NA",
            "spend_usd_mn": round(spend, 2),
            "actual_or_forecast": "Actual" if year <= 2025 else "Forecast"
        })

    # ---------------------------
    # 2. Purchase criteria
    # ---------------------------
    criteria = [
        {"criterion_id": 1, "criterion_name": "Total Cost of Ownership"},
        {"criterion_id": 2, "criterion_name": "Charging Readiness"},
        {"criterion_id": 3, "criterion_name": "Safety"},
        {"criterion_id": 4, "criterion_name": "Brand Reliability"},
        {"criterion_id": 5, "criterion_name": "After-Sales Service"},
    ]

    # ---------------------------
    # 3. Adoption segments
    # ---------------------------
    adoption_segments = [
        {"segment_id": 1, "segment_name": "Innovators", "order_index": 1},
        {"segment_id": 2, "segment_name": "Early Adopters", "order_index": 2},
        {"segment_id": 3, "segment_name": "Early Majority", "order_index": 3},
        {"segment_id": 4, "segment_name": "Late Majority", "order_index": 4},
        {"segment_id": 5, "segment_name": "Laggards", "order_index": 5},
    ]

    # ---------------------------
    # 4. Segment criteria weights (randomized but normalized)
    # ---------------------------
    seg_criteria_weights = []
    for year in years:
        for seg in adoption_segments:
            weights = np.random.dirichlet(np.ones(len(criteria)), size=1)[0]  # normalized
            for i, crit in enumerate(criteria):
                seg_criteria_weights.append({
                    "segment_id": seg["segment_id"],
                    "criterion_id": crit["criterion_id"],
                    "effective_year": year,
                    "weight": round(float(weights[i]), 2)
                })

    # ---------------------------
    # 5. Price sensitivity drivers
    # ---------------------------
    drivers = [
        {"driver_id": 1, "driver_name": "Budget Constraints", "directionality": "negative"},
        {"driver_id": 2, "driver_name": "Government Incentives", "directionality": "positive"},
        {"driver_id": 3, "driver_name": "Differentiation Strategy", "directionality": "positive"},
    ]

    driver_impacts = []
    for year in years:
        for drv in drivers:
            driver_impacts.append({
                "year": year,
                "country": "NA",
                "driver_id": drv["driver_id"],
                "impact_index": round(
                    random.uniform(0.5, 1.0), 2
                ) if drv["directionality"] == "positive"
                else round(random.uniform(-1.0, -0.5), 2)
            })

    # ---------------------------
    # 6. Adoption curve shares
    # ---------------------------
    adoption_curve_share = []
    seg_distribution = [0.05, 0.15, 0.35, 0.3, 0.15]  # district distribution
    spend_distribution = [0.08, 0.2, 0.3, 0.28, 0.14]  # spend distribution

    for year in years:
        for seg, d_share, s_share in zip(adoption_segments, seg_distribution, spend_distribution):
            adoption_curve_share.append({
                "year": year,
                "country": "NA",
                "segment_id": seg["segment_id"],
                "share_of_districts": d_share,
                "share_of_procurement_spend": s_share
            })

    # ---------------------------
    # Final dataset
    # ---------------------------
    dataset = {
        "market_yearly_spend": market_yearly_spend,
        "dim_purchase_criteria": criteria,
        "dim_adoption_segment": adoption_segments,
        "segment_criteria_weight": seg_criteria_weights,
        "dim_price_sensitivity_driver": drivers,
        "price_sensitivity_impact": driver_impacts,
        "adoption_curve_share": adoption_curve_share
    }

    # Save to JSON
    Path(path_to_data).write_text(json.dumps(dataset, indent=2))
    return path_to_data


if __name__ == "__main__":
    path = data_generator(
        seed=42,
        path_to_data="data1.json",  # output dataset filed
    )
    print(f"✅ Data generated at: {path}")
