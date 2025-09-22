from __future__ import annotations

import json
import os
import math
from datetime import date
from typing import Dict, List
import numpy as np
import pandas as pd

def data_generator(
    seed: int = 42,
    path_to_data: str = "data.json",
    countries_csv_path: str = "C:\\Users\\santa\\OneDrive\\Desktop\\biztech_project\\assignment_2\\countries.csv",
    
    city_csv_path: str = "C:\\Users\\santa\\OneDrive\\Desktop\\biztech_project\\assignment_2\\worldcities.csv",
    
) -> str:
    rng = np.random.default_rng(seed)

    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    def linestring_str(lon1: float, lat1: float, lon2: float, lat2: float) -> str:
        geom = {
            "type": "LineString",
            "coordinates": [[float(lon1), float(lat1)], [float(lon2), float(lat2)]],
        }
        import json
        return json.dumps(geom, separators=(",", ":"))

    def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        R = 6371.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlmb = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return R * c

    def campaign_season_for_month(lat: float, month: int) -> str:
        phase = -0.5 if lat < 0 else 0.5
        s = math.sin(2 * math.pi * (month - 1) / 12.0 + phase)
        if s > 0.2:
            return "rainy"
        elif s < -0.2:
            return "dry"
        else:
            return "unknown"

    def choose_source_system() -> str:
        systems = ["DHIS2", "LMIS", "EPI_registry", "Other"]
        probs = [0.55, 0.2, 0.2, 0.05]
        return str(rng.choice(systems, p=probs))

    # Load and filter South America countries
    df_countries = pd.read_csv(countries_csv_path)
    sa_countries = df_countries[df_countries["continent"] == "South America"]

    iso2_to_iso3_map = {
        "AR": "ARG","BO": "BOL","BR": "BRA","CL": "CHL","CO": "COL",
        "PE": "PER","EC": "ECU","UY": "URY","PY": "PRY","VE": "VEN"
    }
    sa_countries["iso3"] = sa_countries["iso2"].map(iso2_to_iso3_map)

    sa_countries = sa_countries.dropna(subset=["iso3"])
    iso3_list = set(sa_countries["iso3"])

    # Load cities filtered to South America countries
    df_cities = pd.read_csv(city_csv_path)
    df_cities = df_cities[df_cities["iso3"].isin(iso3_list)]
    cities: List[Dict] = []

    for idx, city in df_cities.iterrows():
        cities.append({
            "city_id": f"CITY-{idx+1:05d}",
            "city_name": city["city"],
            "country_iso3": city["iso3"],
            "lat": city["lat"],
            "lon": city["lng"],
            "population": int(city["population"]) if not pd.isna(city["population"]) else 0,
            "is_capital": bool(city["capital"] == "primary"),
        })

    # Generate health facilities: 1 national depot per country + 1-3 clinics in top cities
    facilities: List[Dict] = []
    for iso3 in iso3_list:
        country_cities = [c for c in cities if c["country_iso3"] == iso3]
        if not country_cities:
            continue
        nat_city = max(country_cities, key=lambda x: x["population"])
        facilities.append({
            "facility_id": f"HF-{iso3}-NAT-1",
            "facility_name": f"National Depot - {iso3}",
            "facility_type": "depot_national",
            "country_iso3": iso3,
            "lat": nat_city["lat"],
            "lon": nat_city["lon"],
            "operational": True,
        })
        # Add 1-3 clinics in top cities
        top_cities = sorted(country_cities, key=lambda x: x["population"], reverse=True)[:3]
        for i, city in enumerate(top_cities, start=1):
            facilities.append({
                "facility_id": f"HF-{iso3}-CLI-{i}",
                "facility_name": f"Clinic {i} - {city['city_name']}",
                "facility_type": "clinic",
                "country_iso3": iso3,
                "lat": city["lat"] + rng.normal(0, 0.05),  # small random offset
                "lon": city["lon"] + rng.normal(0, 0.05),
                "operational": True,
            })

    # Generate supply routes: from national depot to clinics
    routes: List[Dict] = []
    for iso3 in iso3_list:
        depots = [f for f in facilities if f["country_iso3"] == iso3 and f["facility_type"] == "depot_national"]
        clinics = [f for f in facilities if f["country_iso3"] == iso3 and f["facility_type"] == "clinic"]
        if not depots or not clinics:
            continue
        depot = depots[0]
        for idx, clinic in enumerate(clinics):
            dist = haversine_km(depot["lat"], depot["lon"], clinic["lat"], clinic["lon"])
            route_type = "road" if dist < 500 else "air"
            routes.append({
                "route_id": f"R-{iso3}-{idx+1:03d}",
                "country_iso3": iso3,
                "from_facility_id": depot["facility_id"],
                "to_facility_id": clinic["facility_id"],
                "route_type": route_type,
                "seasonality": "all-year",
                "is_primary": True,
                "length_km": round(dist, 1),
                "geom_line": linestring_str(depot["lon"], depot["lat"], clinic["lon"], clinic["lat"]),
            })

    # Immunization coverage: per country monthly records 2023-01 to 2024-12
    months = [date(y, m, 1) for y in (2023, 2024) for m in range(1, 13)]
    immunization: List[Dict] = []

    for iso3 in iso3_list:
        target_cov = rng.uniform(85, 97)
        base_population = int(sa_countries.loc[sa_countries["iso3"] == iso3, "population"].values[0] * 0.1)
        for dt in months:
            month_idx = dt.month
            seasonal = 0.05 * math.sin(2 * math.pi * (month_idx - 1) / 12.0)
            eligible = max(2000, int(base_population * (1.0 + seasonal + rng.normal(0, 0.02))))
            coverage = clamp(target_cov/100 + rng.normal(0, 0.03), 0.5, 0.995)
            vaccinated = int(coverage * eligible)
            reporting_rate = clamp(0.9 + rng.normal(0, 0.04), 0.5, 1.0)

            immunization.append({
                "record_id": f"IMM-{iso3}-{dt.strftime('%Y%m')}",
                "country_iso3": iso3,
                "month": dt.isoformat(),
                "vaccine_program": "childhood_basic",
                "children_eligible": eligible,
                "children_vaccinated": vaccinated,
                "coverage_pct": round(coverage * 100, 1),
                "reporting_rate_pct": round(reporting_rate * 100, 1),
                "source_system": choose_source_system(),
            })

    payload = {
        "countries": sa_countries.to_dict(orient="records"),
        "cities_major": cities,
        "health_facilities": facilities,
        "supply_routes": routes,
        "immunization_coverage_monthly": immunization,
    }

    out_path = os.path.abspath(path_to_data)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return out_path

if __name__ == "__main__":
    path = data_generator(
        seed=42,
        path_to_data="data2.json",
        # countries_csv_path="countries.csv",
        # city_csv_path="worldcities.csv",
        countries_csv_path = "C:\\Users\\santa\\OneDrive\\Desktop\\biztech_project\\assignment_2\\countries.csv",

        city_csv_path = "C:\\Users\\santa\\OneDrive\\Desktop\\biztech_project\\assignment_2\\worldcities.csv",


    )
    print(f"Data generated at: {path}")
