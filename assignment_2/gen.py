from __future__ import annotations

import json
import math
import os
from datetime import date
from typing import Dict, List, Tuple, Optional

import numpy as np


def data_generator(seed: int = 42, path_to_data: str = "data.json") -> str:
    """
    Generate synthetic South America geospatial, health facilities, supply routes, and
    immunization coverage data consistent with the provided schema. Saves a JSON
    with top-level keys equal to table names.

    Deterministic given the seed.
    """

    rng = np.random.default_rng(seed)

    # -----------------------------------------------
    # Helper functions
    # -----------------------------------------------
    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    def rect_ring(lon: float, lat: float, dx: float, dy: float) -> List[List[float]]:
        # Simple rectangle around (lon, lat)
        return [
            [lon - dx, lat - dy],
            [lon + dx, lat - dy],
            [lon + dx, lat + dy],
            [lon - dx, lat + dy],
            [lon - dx, lat - dy],
        ]

    def multipolygon_str(ring: List[List[float]]) -> str:
        geom = {"type": "MultiPolygon", "coordinates": [[ring]]}
        return json.dumps(geom, separators=(",", ":"))

    def linestring_str(lon1: float, lat1: float, lon2: float, lat2: float) -> str:
        geom = {
            "type": "LineString",
            "coordinates": [[float(lon1), float(lat1)], [float(lon2), float(lat2)]],
        }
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
        # Simple sinusoidal proxy of wet/dry season by latitude
        # phase shifts: southern hemisphere rainy peaks around Jan-Feb; northern around May-Oct
        phase = -0.5 if lat < 0 else 0.5
        s = math.sin(2 * math.pi * (month - 1) / 12.0 + phase)
        if s > 0.2:
            return "rainy"
        elif s < -0.2:
            return "dry"
        else:
            return "unknown"

    def choose_source_system() -> str:
        # Weighted draw: DHIS2 dominant
        systems = ["DHIS2", "LMIS", "EPI_registry", "Other"]
        probs = [0.55, 0.2, 0.2, 0.05]
        return str(rng.choice(systems, p=probs))

    def assign_route_type(country_iso3: str, prov_code: str, distance_km: float, lat: float) -> str:
        # Heuristic: most routes are by road; in low-latitude (Amazon) provinces, some river/mixed; long distances may be air.
        base = {
            "road": 0.75,
            "air": 0.05,
            "river": 0.08,
            "sea": 0.02,
            "mixed": 0.10,
        }
        # Adjust by latitude (closer to equator => slightly more river/mixed), and distance
        if abs(lat) < 12 and country_iso3 in {"BRA", "COL", "PER", "BOL"}:
            base["river"] += 0.05
            base["mixed"] += 0.03
            base["road"] -= 0.06
        if distance_km > 900:
            base["air"] += 0.10
            base["road"] -= 0.08
        probs = np.array([base[k] for k in ["road", "air", "river", "sea", "mixed"]], dtype=float)
        probs = probs / probs.sum()
        return ["road", "air", "river", "sea", "mixed"][int(rng.choice(len(probs), p=probs))]

    def assign_route_seasonality(route_type: str) -> str:
        if route_type == "air":
            return "all-year"
        if route_type == "road":
            return str(rng.choice(["all-year", "seasonal", "dry-only"], p=[0.75, 0.15, 0.10]))
        if route_type == "river":
            return str(rng.choice(["rainy-only", "seasonal", "all-year"], p=[0.6, 0.3, 0.1]))
        if route_type == "sea":
            return str(rng.choice(["all-year", "seasonal"], p=[0.8, 0.2]))
        return "seasonal"

    # -----------------------------------------------
    # Reference entities
    # -----------------------------------------------
    countries_master = [
        {"iso3": "ARG", "name": "Argentina", "centroid": (-34.0, -64.0)},
        {"iso3": "BOL", "name": "Bolivia", "centroid": (-16.3, -64.7)},
        {"iso3": "BRA", "name": "Brazil", "centroid": (-10.0, -55.0)},
        {"iso3": "CHL", "name": "Chile", "centroid": (-33.0, -71.0)},
        {"iso3": "COL", "name": "Colombia", "centroid": (4.6, -74.1)},
        {"iso3": "PER", "name": "Peru", "centroid": (-9.2, -75.0)},
    ]

    # Country geometries are simple rectangles around centroids (synthetic baselayer)
    countries: List[Dict] = []
    for c in countries_master:
        latc, lonc = float(c["centroid"][0]), float(c["centroid"][1])
        ring = rect_ring(lonc, latc, dx=7.0, dy=5.0)
        countries.append(
            {
                "country_iso3": c["iso3"],
                "country_name": c["name"],
                "geom_polygon": multipolygon_str(ring),
                "centroid_lat": round(latc, 4),
                "centroid_lon": round(lonc, 4),
            }
        )

    # Provinces: 3 per country
    provinces: List[Dict] = []
    prov_index: Dict[str, List[Dict]] = {}
    for c in countries:
        iso3 = c["country_iso3"]
        cname = c["country_name"]
        base_lat, base_lon = c["centroid_lat"], c["centroid_lon"]
        provs_for_country: List[Dict] = []
        for i, (dlat, dlon) in enumerate([(-2.0, -2.5), (0.3, 0.0), (2.2, 2.3)], start=1):
            prov_code = f"{iso3}-P{i}"
            prov_name = [f"Northern {cname}", f"Central {cname}", f"Southern {cname}"][i - 1]
            plat = round(base_lat + dlat + float(rng.normal(0, 0.2)), 4)
            plon = round(base_lon + dlon + float(rng.normal(0, 0.2)), 4)
            ring = rect_ring(plon, plat, dx=2.0, dy=1.5)
            record = {
                "prov_code": prov_code,
                "prov_name": prov_name,
                "country_iso3": iso3,
                "geom_polygon": multipolygon_str(ring),
                "centroid_lat": plat,
                "centroid_lon": plon,
            }
            provinces.append(record)
            provs_for_country.append(record)
        prov_index[iso3] = provs_for_country

    # Cities: province capital per province + national capital in central province
    cities: List[Dict] = []
    city_counter = 1
    national_capital_names = {
        "ARG": "Buenos Aires",
        "BOL": "La Paz",
        "BRA": "Brasília",
        "CHL": "Santiago",
        "COL": "Bogotá",
        "PER": "Lima",
    }

    # Keep track of province capitals to align facilities
    province_capital_coords: Dict[str, Tuple[float, float]] = {}

    for c in countries:
        iso3 = c["country_iso3"]
        cname = c["country_name"]
        provs = prov_index[iso3]

        # First, province capitals
        for p in provs:
            plat, plon = p["centroid_lat"], p["centroid_lon"]
            # small offsets for city point
            lat = round(plat + float(rng.normal(0, 0.15)), 5)
            lon = round(plon + float(rng.normal(0, 0.15)), 5)
            province_capital_coords[p["prov_code"]] = (lat, lon)
            pop = int(rng.uniform(120_000, 1_000_000))
            city_id = f"CITY-{city_counter:04d}"
            city_counter += 1
            cities.append(
                {
                    "city_id": city_id,
                    "city_name": f"{p['prov_name'].split()[0]} Capital",
                    "country_iso3": iso3,
                    "prov_code": p["prov_code"],
                    "lat": float(lat),
                    "lon": float(lon),
                    "population": pop,
                    "is_capital": True,  # provincial capital
                }
            )

        # National capital in central province (index 1)
        central_prov = provs[1]
        lat, lon = province_capital_coords[central_prov["prov_code"]]
        # Slight nudge so it is not identical to the provincial capital point
        lat = round(lat + float(rng.normal(0.0, 0.05)), 5)
        lon = round(lon + float(rng.normal(0.0, 0.05)), 5)
        pop = int(rng.uniform(800_000, 12_000_000))
        city_id = f"CITY-{city_counter:04d}"
        city_counter += 1
        cities.append(
            {
                "city_id": city_id,
                "city_name": national_capital_names.get(iso3, f"Capital of {cname}"),
                "country_iso3": iso3,
                "prov_code": central_prov["prov_code"],
                "lat": float(lat),
                "lon": float(lon),
                "population": pop,
                "is_capital": True,  # national capital
            }
        )

        # Additional major cities per province
        for p in provs:
            n_extra = int(rng.integers(1, 3))  # 1-2 extra cities per province
            for _ in range(n_extra):
                base_lat, base_lon = p["centroid_lat"], p["centroid_lon"]
                lat = round(base_lat + float(rng.normal(0, 0.35)), 5)
                lon = round(base_lon + float(rng.normal(0, 0.35)), 5)
                pop = int(rng.uniform(80_000, 900_000))
                city_id = f"CITY-{city_counter:04d}"
                city_counter += 1
                name_prefix = str(rng.choice(["San", "Santa", "Puerto", "Nueva", "Villa"]))
                name_core = str(rng.choice(["Esperanza", "Victoria", "Aurora", "Sol", "Verde", "Rosa"]))
                cities.append(
                    {
                        "city_id": city_id,
                        "city_name": f"{name_prefix} {name_core}",
                        "country_iso3": iso3,
                        "prov_code": p["prov_code"],
                        "lat": float(lat),
                        "lon": float(lon),
                        "population": pop,
                        "is_capital": False,
                    }
                )

    # Health facilities: 1 national depot per country, 1 regional depot per province, 4-8 clinics per province
    facilities: List[Dict] = []
    facility_coords: Dict[str, Tuple[float, float]] = {}

    for c in countries:
        iso3 = c["country_iso3"]
        cname = c["country_name"]
        provs = prov_index[iso3]

        # National depot near national capital (central province)
        central_prov = provs[1]
        cap_lat, cap_lon = province_capital_coords[central_prov["prov_code"]]
        lat = round(cap_lat + float(rng.normal(0, 0.08)), 6)
        lon = round(cap_lon + float(rng.normal(0, 0.08)), 6)
        fid_nat = f"HF-{iso3}-NAT-1"
        nat_record = {
            "facility_id": fid_nat,
            "facility_name": f"National Depot - {cname}",
            "facility_type": "depot_national",
            "country_iso3": iso3,
            "prov_code": central_prov["prov_code"],
            "lat": float(lat),
            "lon": float(lon),
            "operational": True,
        }
        facilities.append(nat_record)
        facility_coords[fid_nat] = (float(lat), float(lon))

        # Regional depots and clinics
        for p in provs:
            plat, plon = province_capital_coords[p["prov_code"]]
            # Regional depot near province capital
            lat = round(plat + float(rng.normal(0, 0.06)), 6)
            lon = round(plon + float(rng.normal(0, 0.06)), 6)
            fid_reg = f"HF-{p['prov_code']}-RD-1"
            facilities.append(
                {
                    "facility_id": fid_reg,
                    "facility_name": f"Regional Depot - {p['prov_name']}",
                    "facility_type": "depot_regional",
                    "country_iso3": iso3,
                    "prov_code": p["prov_code"],
                    "lat": float(lat),
                    "lon": float(lon),
                    "operational": True,
                }
            )
            facility_coords[fid_reg] = (float(lat), float(lon))

            # Clinics scattered in province
            n_clinics = int(rng.integers(4, 9))
            for n in range(1, n_clinics + 1):
                lat = round(p["centroid_lat"] + float(rng.normal(0, 0.5)), 6)
                lon = round(p["centroid_lon"] + float(rng.normal(0, 0.5)), 6)
                fid_cli = f"HF-{p['prov_code']}-CL-{n}"
                facilities.append(
                    {
                        "facility_id": fid_cli,
                        "facility_name": f"Clinic {n} - {p['prov_name']}",
                        "facility_type": "clinic",
                        "country_iso3": iso3,
                        "prov_code": p["prov_code"],
                        "lat": float(lat),
                        "lon": float(lon),
                        "operational": bool(rng.choice([True, False], p=[0.92, 0.08])),
                    }
                )
                facility_coords[fid_cli] = (float(lat), float(lon))

    # Supply routes: national -> regional (primary), regional -> clinics
    routes: List[Dict] = []
    route_counter: Dict[str, int] = {c["country_iso3"]: 1 for c in countries}

    for c in countries:
        iso3 = c["country_iso3"]
        provs = prov_index[iso3]
        fid_nat = f"HF-{iso3}-NAT-1"
        lat_nat, lon_nat = facility_coords[fid_nat]

        # national to regional depots
        for p in provs:
            fid_reg = f"HF-{p['prov_code']}-RD-1"
            lat_reg, lon_reg = facility_coords[fid_reg]
            dist = haversine_km(lat_nat, lon_nat, lat_reg, lon_reg)
            dist_curvy = dist * float(rng.uniform(1.05, 1.25))
            rtype = assign_route_type(iso3, p["prov_code"], dist_curvy, p["centroid_lat"])
            season = assign_route_seasonality(rtype)
            rid = f"R-{iso3}-{route_counter[iso3]:03d}"
            route_counter[iso3] += 1
            routes.append(
                {
                    "route_id": rid,
                    "country_iso3": iso3,
                    "from_facility_id": fid_nat,
                    "to_facility_id": fid_reg,
                    "route_type": rtype,
                    "seasonality": season,
                    "is_primary": True,
                    "length_km": round(float(dist_curvy), 1),
                    "geom_line": linestring_str(lon_nat, lat_nat, lon_reg, lat_reg),
                }
            )

        # regional to clinics
        for p in provs:
            fid_reg = f"HF-{p['prov_code']}-RD-1"
            lat_reg, lon_reg = facility_coords[fid_reg]
            # list clinics for this province
            for fid_cli, (lat_cli, lon_cli) in facility_coords.items():
                if fid_cli.startswith(f"HF-{p['prov_code']}-CL-"):
                    dist = haversine_km(lat_reg, lon_reg, lat_cli, lon_cli)
                    dist_curvy = dist * float(rng.uniform(1.05, 1.35))
                    rtype = assign_route_type(iso3, p["prov_code"], dist_curvy, p["centroid_lat"])
                    season = assign_route_seasonality(rtype)
                    rid = f"R-{iso3}-{route_counter[iso3]:03d}"
                    route_counter[iso3] += 1
                    routes.append(
                        {
                            "route_id": rid,
                            "country_iso3": iso3,
                            "from_facility_id": fid_reg,
                            "to_facility_id": fid_cli,
                            "route_type": rtype,
                            "seasonality": season,
                            "is_primary": bool(rng.choice([True, False], p=[0.6, 0.4])),
                            "length_km": round(float(dist_curvy), 1),
                            "geom_line": linestring_str(lon_reg, lat_reg, lon_cli, lat_cli),
                        }
                    )

    # Coverage tiers (fixed)
    coverage_tiers = [
        {"tier_id": 1, "tier_label": "<80%", "min_pct": 0.0, "max_pct": 80.0, "color_hex": "#d73027"},
        {"tier_id": 2, "tier_label": "80–89.9%", "min_pct": 80.0, "max_pct": 90.0, "color_hex": "#fc8d59"},
        {"tier_id": 3, "tier_label": "90–94.9%", "min_pct": 90.0, "max_pct": 95.0, "color_hex": "#fee08b"},
        {"tier_id": 4, "tier_label": ">=95%", "min_pct": 95.0, "max_pct": None, "color_hex": "#1a9850"},
    ]

    def tier_for_pct(pct: float) -> int:
        if pct < 80.0:
            return 1
        if pct < 90.0:
            return 2
        if pct < 95.0:
            return 3
        return 4

    # National targets per country (single active record)
    national_targets: List[Dict] = []
    for c in countries:
        iso3 = c["country_iso3"]
        target = round(float(rng.uniform(90.0, 97.0)), 1)
        national_targets.append(
            {
                "country_iso3": iso3,
                "vaccine_program": "childhood_basic",
                "effective_start_date": "2023-01-01",
                "effective_end_date": None,
                "target_coverage_pct": target,
            }
        )

    # Immunization coverage monthly for fixed window: 2023-01 to 2024-12 (24 months)
    months: List[date] = []
    for y in (2023, 2024):
        for m in range(1, 13):
            months.append(date(y, m, 1))

    # Province baseline parameters
    prov_baselines: Dict[str, Dict[str, float]] = {}
    for p in provinces:
        base_eligible = int(rng.integers(4_000, 18_000))
        base_cov = float(rng.uniform(0.82, 0.97))
        base_rr = float(rng.uniform(0.78, 0.99))
        phase = float(rng.uniform(-math.pi, math.pi))
        prov_baselines[p["prov_code"]] = {
            "eligible": base_eligible,
            "coverage": base_cov,
            "reporting": base_rr,
            "phase": phase,
        }

    immunization: List[Dict] = []
    for p in provinces:
        prov_code = p["prov_code"]
        iso3 = p["country_iso3"]
        plat, plon = p["centroid_lat"], p["centroid_lon"]
        base = prov_baselines[prov_code]
        for dt in months:
            month_idx = dt.month
            # seasonal multiplier using sine wave
            seasonal = math.sin(2 * math.pi * (month_idx - 1) / 12.0 + base["phase"]) * 0.05
            eligible = int(round(base["eligible"] * (1.0 + seasonal + float(rng.normal(0, 0.02)))))
            eligible = max(1500, eligible)

            # reporting rate with rainy penalty
            season_label = campaign_season_for_month(plat, month_idx)
            penalty = 0.0
            if season_label == "rainy":
                penalty = float(rng.uniform(0.03, 0.08))
            rr = clamp(base["reporting"] - penalty + float(rng.normal(0, 0.03)), 0.5, 1.0)

            # coverage influenced by reporting and season
            cov = base["coverage"] - (penalty * 0.5) + float(rng.normal(0, 0.02))
            cov = clamp(cov, 0.55, 0.995)

            vaccinated = int(math.floor(cov * eligible))
            vaccinated = max(0, min(vaccinated, eligible))
            cov_pct = 0.0 if eligible == 0 else (vaccinated / eligible) * 100.0
            cov_pct = float(round(cov_pct, 1))
            rr_pct = float(round(rr * 100.0, 1))

            immunization.append(
                {
                    "record_id": f"ICM-{prov_code}-{dt.strftime('%Y%m')}",
                    "country_iso3": iso3,
                    "prov_code": prov_code,
                    "month": dt.isoformat(),
                    "vaccine_program": "childhood_basic",
                    "campaign_season": season_label,
                    "children_eligible": int(eligible),
                    "children_vaccinated": int(vaccinated),
                    "coverage_pct": cov_pct,
                    "coverage_tier_id": int(tier_for_pct(cov_pct)),
                    "reporting_rate_pct": rr_pct,
                    "source_system": choose_source_system(),
                }
            )

    # Assemble final payload
    payload = {
        "countries": countries,
        "provinces_l1": provinces,
        "cities_major": cities,
        "health_facilities": facilities,
        "supply_routes": routes,
        "immunization_coverage_monthly": immunization,
        "national_targets": national_targets,
        "coverage_tiers": coverage_tiers,
    }

    # Ensure directory exists and dump json
    out_path = os.path.abspath(path_to_data)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return out_path
    # ---------------------- Monthly trade data ----------------------      
if __name__ == "__main__":
    path = data_generator(seed=42, path_to_data="data.json")
    print(f"Data generated at: {path}")

