from typing import List, Dict, Any
from pathlib import Path
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _df_records_native(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame to a list of records with native Python types for JSON serialization."""
    records = df.to_dict(orient="records")
    out = []
    for rec in records:
        new_rec: Dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, (np.integer,)):
                new_rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                new_rec[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                new_rec[k] = bool(v)
            else:
                new_rec[k] = v
        out.append(new_rec)
    return out


def data_generator(seed: int = 42, path_to_data: str = "data.json") -> str:
    """
    Generate synthetic, coherent monthly energy data matching the provided schema and save as JSON.

    Deterministic given the seed.

    Parameters
    - seed: RNG seed for reproducibility.
    - path_to_data: Output JSON file path.

    Returns
    - The path (string) to the saved JSON file.
    """
    rng = np.random.default_rng(seed)

    # ---------------------- Dimensions ----------------------
    countries_meta = [
        {
            "country_id": "SCT",
            "country_name": "Scotland",
            "iso_3166_2_or_zone": "GB-SCT",
            "region": "UK",
            "display_order": 1,
            "color_hex": "#1f77b4",
            "source_dataset": "National Grid ESO / BMRS Open Data",
        },
        {
            "country_id": "DNK",
            "country_name": "Denmark",
            "iso_3166_2_or_zone": "DK",
            "region": "Nordic",
            "display_order": 2,
            "color_hex": "#ff7f0e",
            "source_dataset": "Energinet Open Data",
        },
        {
            "country_id": "ESP",
            "country_name": "Spain",
            "iso_3166_2_or_zone": "ES",
            "region": "Iberia",
            "display_order": 3,
            "color_hex": "#2ca02c",
            "source_dataset": "Red Eléctrica de España (REE) API",
        },
        {
            "country_id": "NOR",
            "country_name": "Norway",
            "iso_3166_2_or_zone": "NO",
            "region": "Nordic",
            "display_order": 4,
            "color_hex": "#7f7f7f",
            "source_dataset": "Statnett Open Data",
        },
    ]

    dim_country_cols = [
        "country_id",
        "country_name",
        "iso_3166_2_or_zone",
        "region",
        "display_order",
        "color_hex",
    ]
    dim_country = pd.DataFrame([{k: c[k] for k in dim_country_cols} for c in countries_meta])

    # Month dimension: fixed, deterministic range
    start_month = pd.Timestamp("2022-01-01")
    end_month = pd.Timestamp("2024-12-01")
    months = pd.date_range(start=start_month, end=end_month, freq="MS")

    eng_abbr = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]

    dim_month = pd.DataFrame(
        {
            "month_id": [f"{d.year:04d}-{d.month:02d}-01" for d in months],
            "year": [int(d.year) for d in months],
            "month_no": [int(d.month) for d in months],
        }
    )
    dim_month["month_label"] = [f"{eng_abbr[m-1]} {y}" for m, y in zip(dim_month["month_no"], dim_month["year"])]
    dim_month["quarter"] = [f"Q{((m-1)//3)+1}" for m in dim_month["month_no"]]

    # Seasonal signal for northern hemisphere wind (winter-peaking): s in [-1, 1], s=+1 in Jan
    month_numbers = dim_month["month_no"].to_numpy()
    s = np.cos(2 * np.pi * (month_numbers - 1) / 12.0)

    # Month index for trend growth
    t = np.arange(len(months), dtype=float)

    # Pre-compute month-level data quality flags (shared across facts)
    flags = []
    n = len(months)
    for i in range(n):
        if i >= n - 2:
            flags.append("estimated")
        elif i <= n - 7 and rng.random() < 0.07:
            flags.append("revised")
        else:
            flags.append("actual")

    last_updated_utc = "2025-01-01T00:00:00Z"

    # ---------------------- Facts: Wind Generation ----------------------
    gen_params = {
        "SCT": {"base": 4500.0, "amp": 0.35, "growth": 0.04, "noise_sd": 0.10},
        "DNK": {"base": 1300.0, "amp": 0.30, "growth": 0.02, "noise_sd": 0.10},
        "ESP": {"base": 5500.0, "amp": 0.18, "growth": 0.03, "noise_sd": 0.08},
        "NOR": {"base": 1200.0, "amp": 0.32, "growth": 0.05, "noise_sd": 0.10},
    }

    gen_records: List[Dict[str, Any]] = []

    for c in countries_meta:
        cid = c["country_id"]
        params = gen_params[cid]
        trend = (1.0 + params["growth"]) ** (t / 12.0)
        mult_noise = np.clip(1.0 + rng.normal(0.0, params["noise_sd"], size=len(months)), 0.7, 1.3)
        gen = params["base"] * trend * (1.0 + params["amp"] * s) * mult_noise
        gen = np.clip(gen, 0.0, 15000.0)
        gen = np.round(gen, 1)

        for i, d in enumerate(dim_month["month_id"]):
            gen_records.append(
                {
                    "month_id": d,
                    "country_id": cid,
                    "technology": "onshore_wind",
                    "generation_gwh": float(gen[i]),
                    "data_quality_flag": flags[i],
                    "source_dataset": c["source_dataset"],
                    "last_updated_utc": last_updated_utc,
                }
            )

    fact_monthly_wind_generation = pd.DataFrame(gen_records)

    # ---------------------- Facts: Cross-border Trade ----------------------
    trade_params = {
        "SCT": {
            "base_ex": 1700.0,
            "base_im": 900.0,
            "e_sens": 0.35,
            "i_sens": 0.25,
            "noise_ex": 100.0,
            "noise_im": 90.0,
            "growth": 0.01,
        },
        "DNK": {
            "base_ex": 1500.0,
            "base_im": 800.0,
            "e_sens": 0.30,
            "i_sens": 0.20,
            "noise_ex": 90.0,
            "noise_im": 80.0,
            "growth": 0.01,
        },
        "ESP": {
            "base_ex": 1200.0,
            "base_im": 1400.0,
            "e_sens": 0.10,
            "i_sens": 0.10,
            "noise_ex": 80.0,
            "noise_im": 90.0,
            "growth": 0.01,
        },
        "NOR": {
            "base_ex": 2100.0,
            "base_im": 600.0,
            "e_sens": 0.35,
            "i_sens": 0.25,
            "noise_ex": 110.0,
            "noise_im": 90.0,
            "growth": 0.015,
        },
    }

    trade_records: List[Dict[str, Any]] = []

    # Map generation by (country, month_index) to help correlate exports with wind
    gen_map: Dict[str, np.ndarray] = {}
    for c in countries_meta:
        cid = c["country_id"]
        gen_map[cid] = fact_monthly_wind_generation.loc[
            fact_monthly_wind_generation["country_id"] == cid, "generation_gwh"
        ].to_numpy()

    for c in countries_meta:
        cid = c["country_id"]
        p = trade_params[cid]
        trend_trade = (1.0 + p["growth"]) ** (t / 12.0)

        # Seasonal component around base; exports correlate positively with s and with generation
        ex = (
            p["base_ex"]
            * trend_trade
            * (1.0 + p["e_sens"] * s)
            + rng.normal(0.0, p["noise_ex"], size=len(months))
            + 0.02 * gen_map[cid]
        )
        # Imports inversely related to season; slightly higher when generation is lower
        im = (
            p["base_im"]
            * trend_trade
            * (1.0 - p["i_sens"] * s)
            + rng.normal(0.0, p["noise_im"], size=len(months))
            + 0.005 * np.maximum(0.0, 6000.0 - gen_map[cid])
        )

        ex = np.clip(ex, 0.0, 10000.0)
        im = np.clip(im, 0.0, 10000.0)
        net = ex - im

        ex = np.round(ex, 1)
        im = np.round(im, 1)
        net = np.round(net, 1)

        for i, d in enumerate(dim_month["month_id"]):
            trade_records.append(
                {
                    "month_id": d,
                    "country_id": cid,
                    "exports_gwh": float(ex[i]),
                    "imports_gwh": float(im[i]),
                    "net_exports_gwh": float(net[i]),
                    "data_quality_flag": flags[i],
                    "source_dataset": c["source_dataset"],
                    "last_updated_utc": last_updated_utc,
                }
            )

    fact_monthly_crossborder_trade = pd.DataFrame(trade_records)

    # ---------------------- Assemble JSON payload ----------------------
    payload = {
        "dim_country": _df_records_native(dim_country),
        "dim_month": _df_records_native(dim_month),
        "fact_monthly_wind_generation": _df_records_native(fact_monthly_wind_generation),
        "fact_monthly_crossborder_trade": _df_records_native(fact_monthly_crossborder_trade),
    }

    # Ensure parent directory exists and write file
    out_path = Path(path_to_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return str(out_path)
if __name__ == "__main__":
    path = data_generator()
    print(f"Data saved to {path}")