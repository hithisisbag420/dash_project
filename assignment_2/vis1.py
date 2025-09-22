from typing import Any, Dict, Iterable, List, Optional, Tuple
import json
from datetime import datetime
import math
import statistics

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _as_table(data_root: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    # Existing code unchanged
    if name in data_root and isinstance(data_root[name], list):
        return data_root[name]
    if "tables" in data_root and isinstance(data_root["tables"], dict):
        t = data_root["tables"].get(name)
        if isinstance(t, list):
            return t
        if isinstance(t, dict):
            for k in ("rows", "data", "records"):
                if k in t and isinstance(t[k], list):
                    return t[k]
    if "tables" in data_root and isinstance(data_root["tables"], list):
        for t in data_root["tables"]:
            if isinstance(t, dict) and t.get("table_name") == name:
                for k in ("rows", "data", "records"):
                    if k in t and isinstance(t[k], list):
                        return t[k]
    return []


def _parse_date(val: Any) -> Optional[datetime]:
    # Existing code unchanged
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, (int, float)):
        try:
            return datetime.fromtimestamp(val)
        except Exception:
            return None
    if isinstance(val, str):
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m", "%Y/%m", "%Y%m%d"):
            try:
                return datetime.strptime(val[:10], fmt)
            except Exception:
                continue
        try:
            return datetime.fromisoformat(val.replace("Z", ""))
        except Exception:
            return None
    return None


def _ensure_feature_from_geom(geom_or_feature: Dict[str, Any], feature_id: str, properties: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Existing code unchanged
    if not isinstance(geom_or_feature, dict):
        return None
    g = geom_or_feature
    if g.get("type") == "Feature":
        feat = g.copy()
        feat.setdefault("properties", {})
        feat["properties"].update(properties)
        feat["id"] = feature_id
        return feat
    if g.get("type") in ("Polygon", "MultiPolygon"):
        return {
            "type": "Feature",
            "id": feature_id,
            "properties": properties,
            "geometry": g,
        }
    if g.get("type") == "FeatureCollection":
        feats = g.get("features") or []
        if len(feats) > 0:
            f0 = feats[0]
            if isinstance(f0, dict) and f0.get("type") == "Feature":
                f0 = f0.copy()
                f0.setdefault("properties", {})
                f0["properties"].update(properties)
                f0["id"] = feature_id
                return f0
    return None


def _parse_geojson_str(s: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(s, str):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _build_feature_collection(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"type": "FeatureCollection", "features": features}


def _tier_palette_from_table(tiers_tbl: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if tiers_tbl:
        def _key(r: Dict[str, Any]):
            if r.get("min_pct") is not None:
                return float(r.get("min_pct", 0))
            return float(r.get("tier_id", 0))
        tiers_sorted = sorted(tiers_tbl, key=_key)
        out = []
        for r in tiers_sorted:
            out.append({
                "id": r.get("tier_id"),
                "label": str(r.get("tier_label", "")),
                "color": str(r.get("color_hex", "#AAAAAA")),
                "min": r.get("min_pct"),
                "max": r.get("max_pct"),
            })
        return out
    return [
        {"id": 1, "label": "<80%", "color": "#d73027", "min": 0.0, "max": 80.0},
        {"id": 2, "label": "80–89.9%", "color": "#fc8d59", "min": 80.0, "max": 90.0},
        {"id": 3, "label": "90–94.9%", "color": "#fee08b", "min": 90.0, "max": 95.0},
        {"id": 4, "label": ">=95%", "color": "#1a9850", "min": 95.0, "max": None},
    ]


def _assign_tier_from_pct(pct: Optional[float], tiers: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    if pct is None:
        return None, None, None
    try:
        val = float(pct)
    except Exception:
        return None, None, None
    for t in tiers:
        mn = -math.inf if t.get("min") is None else float(t.get("min"))
        mx = math.inf if t.get("max") is None else float(t.get("max"))
        if val >= mn and val < mx:
            return t["id"], t["label"], t["color"]
    last = tiers[-1]
    return last["id"], last["label"], last["color"]


def _normalize_colorscale(colors: List[str]) -> List[List[object]]:
    n = max(1, len(colors))
    scale: List[List[object]] = []
    for i, c in enumerate(colors):
        left = i / n
        right = (i + 1) / n
        scale.append([left, c])
        scale.append([right, c])
    return scale


def _first_non_null(vals: Iterable[Any]) -> Optional[Any]:
    for v in vals:
        if v is not None:
            return v
    return None


def data_visualizer(path_to_data: str = "data.json") -> go.Figure:
    with open(path_to_data, "r", encoding="utf-8") as f:
        root = json.load(f)

    countries_tbl = _as_table(root, "countries")
    provinces_tbl = _as_table(root, "provinces_l1")
    cities_tbl = _as_table(root, "cities_major")
    facilities_tbl = _as_table(root, "health_facilities")
    routes_tbl = _as_table(root, "supply_routes")
    monthly_tbl = _as_table(root, "immunization_coverage_monthly")
    national_targets_tbl = _as_table(root, "national_targets")
    tiers_tbl = _as_table(root, "coverage_tiers")

    tiers = _tier_palette_from_table(tiers_tbl)
    tier_id_to_info = {t["id"]: t for t in tiers}

    # Filter choice: dry, rainy or all seasons (default all)
    season_filter = "all"  # Changeable to dry or rainy for filtered view

    # Filter monthly data by season if needed
    if season_filter in ["dry", "rainy"]:
        filtered_monthly_tbl = [m for m in monthly_tbl if m.get("campaign_season") == season_filter]
    else:
        filtered_monthly_tbl = monthly_tbl

    # Latest month determination
    latest_month = None
    for r in filtered_monthly_tbl:
        dt = _parse_date(r.get("month"))
        if dt is not None and (latest_month is None or dt > latest_month):
            latest_month = dt

    # Build province coverage for latest month considering season filter
    coverage_by_prov = {}
    if latest_month is not None:
        for r in filtered_monthly_tbl:
            dt = _parse_date(r.get("month"))
            if dt != latest_month:
                continue
            prov = r.get("prov_code")
            pct = r.get("coverage_pct")
            tier_id = r.get("coverage_tier_id")
            if prov and tier_id in tier_id_to_info:
                info = tier_id_to_info[tier_id]
                coverage_by_prov[prov] = {
                    "pct": pct,
                    "tier_id": tier_id,
                    "tier_label": info["label"],
                    "color": info["color"],
                }
            elif prov:
                assigned = _assign_tier_from_pct(pct, tiers)
                coverage_by_prov[prov] = {
                    "pct": pct,
                    "tier_id": assigned[0],
                    "tier_label": assigned[1],
                    "color": assigned[2],
                }

    # Construct province features with coloring by coverage tier
    prov_features = []
    prov_codes_order = []
    prov_fill_values = []
    tier_labels_order = [t["label"] for t in tiers]
    colors_for_scale = [t["color"] for t in tiers]
    no_data_index = len(colors_for_scale)
    colors_for_scale.append("#c0c0c0")  # For no data

    for r in provinces_tbl:
        prov_code = r.get("prov_code")
        if not prov_code:
            continue
        g = _parse_geojson_str(r.get("geom_polygon"))
        feat = _ensure_feature_from_geom(g, prov_code, {
            "prov_code": prov_code,
            "prov_name": r.get("prov_name"),
            "country_iso3": r.get("country_iso3"),
        })
        if not feat:
            continue
        prov_features.append(feat)
        prov_codes_order.append(prov_code)
        info = coverage_by_prov.get(prov_code)
        idx = no_data_index
        if info and info.get("tier_id") is not None:
            try:
                idx = next(i for i, t in enumerate(tiers) if t["id"] == info["tier_id"])
            except StopIteration:
                idx = no_data_index
        prov_fill_values.append(idx)

    prov_fc = _build_feature_collection(prov_features)
    colorscale = _normalize_colorscale(colors_for_scale)
    zmin, zmax = -0.5, len(colors_for_scale) - 0.5

    hover_texts = []
    for prov in prov_codes_order:
        pr = next((p for p in provinces_tbl if p.get("prov_code") == prov), {})
        prov_name = pr.get("prov_name", prov)
        country = pr.get("country_iso3", "")
        info = coverage_by_prov.get(prov)
        if info and info.get("pct") is not None:
            hover_text = f"{prov_name} ({country})<br>Coverage: {info['pct']:.1f}%<br>Tier: {info.get('tier_label')}"
        else:
            hover_text = f"{prov_name} ({country})<br>No data"
        hover_texts.append(hover_text)

    choro = go.Choropleth(
        geojson=prov_fc,
        featureidkey="properties.prov_code",
        locations=prov_codes_order,
        z=prov_fill_values,
        zmin=zmin,
        zmax=zmax,
        colorscale=colorscale,
        showscale=False,
        hoverinfo="text",
        text=hover_texts,
        marker_line_width=0.6,
        marker_line_color="#b22222",
        name="Coverage tier",
        showlegend=False,
    )

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.75, 0.25],
        specs=[[{"type": "choropleth"}], [{"type": "table"}]],
        vertical_spacing=0.05,
    )
    fig.add_trace(choro, row=1, col=1)

    # Major cities layer
    if cities_tbl:
        cap_lats, cap_lons, cap_text = [], [], []
        oth_lats, oth_lons, oth_text = [], [], []
        for c in cities_tbl:
            lat, lon = c.get("lat"), c.get("lon")
            if lat is None or lon is None:
                continue
            name = c.get("city_name") or "City"
            if c.get("is_capital"):
                cap_lats.append(lat)
                cap_lons.append(lon)
                cap_text.append(name)
            else:
                oth_lats.append(lat)
                oth_lons.append(lon)
                oth_text.append(name)
        if oth_lats:
            fig.add_trace(go.Scattergeo(
                lon=oth_lons, lat=oth_lats, text=oth_text,
                mode="markers", marker=dict(size=5, color="#2b2b2b"),
                name="Major cities"
            ), row=1, col=1)
        if cap_lats:
            fig.add_trace(go.Scattergeo(
                lon=cap_lons, lat=cap_lats, text=cap_text,
                mode="markers+text", textposition="top center",
                textfont=dict(size=10, color="#000000"),
                marker=dict(size=8, color="#000000"),
                name="Capitals"
            ), row=1, col=1)

    # Supply routes
    any_primary_added = False
    any_other_added = False
    for r in routes_tbl or []:
        geom = _parse_geojson_str(r.get("geom_line"))
        if not isinstance(geom, dict):
            continue
        lines = []
        if geom.get("type") == "LineString":
            coords = geom.get("coordinates") or []
            if coords:
                lines.append([(float(x[0]), float(x[1])) for x in coords])
        elif geom.get("type") == "MultiLineString":
            for seg in geom.get("coordinates") or []:
                if seg:
                    lines.append([(float(x[0]), float(x[1])) for x in seg])
        elif geom.get("type") == "Feature":
            g2 = geom.get("geometry", {})
            if g2.get("type") in ("LineString", "MultiLineString"):
                if g2.get("type") == "LineString":
                    coords = g2.get("coordinates") or []
                    if coords:
                        lines.append([(float(x[0]), float(x[1])) for x in coords])
                else:
                    for seg in g2.get("coordinates") or []:
                        if seg:
                            lines.append([(float(x[0]), float(x[1])) for x in seg])
        if not lines:
            continue
        is_primary = bool(r.get("is_primary"))
        color = "#cc2f4a" if is_primary else "#7f7f7f"
        width = 2.5 if is_primary else 1.2
        dash = "solid" if is_primary else "dot"
        showlegend = False
        name = "Primary route" if is_primary else "Other route"
        if is_primary and not any_primary_added:
            showlegend = True
            any_primary_added = True
        if not is_primary and not any_other_added:
            showlegend = True
            any_other_added = True
        for seg in lines:
            lons = [pt[0] for pt in seg]
            lats = [pt[1] for pt in seg]
            fig.add_trace(go.Scattergeo(
                lon=lons, lat=lats,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                name=name,
                showlegend=showlegend,
                hoverinfo="skip",
            ), row=1, col=1)
            showlegend = False

    # Build KPI panel data: national average coverage, targets, and monthly changes
    kpi_rows = []
    for country in countries_tbl:
        iso3 = country.get("country_iso3")
        cname = country.get("country_name")
        # Provinces for country
        provs = [p for p in provinces_tbl if p["country_iso3"] == iso3]
        # Latest month coverage for provinces (filtered by season)
        covs_latest = []
        covs_prev = []
        if latest_month:
            prev_month_year = latest_month.year
            prev_month_month = latest_month.month - 1
            if prev_month_month == 0:
                prev_month_month = 12
                prev_month_year -= 1
            prev_month = datetime(prev_month_year, prev_month_month, 1)
            for prov in provs:
                latest_rec = next(
                    (m for m in filtered_monthly_tbl if m.get("prov_code") == prov["prov_code"] and _parse_date(m.get("month")) == latest_month),
                    None,
                )
                prev_rec = next(
                    (m for m in filtered_monthly_tbl if m.get("prov_code") == prov["prov_code"] and _parse_date(m.get("month")) == prev_month),
                    None,
                )
                if latest_rec and latest_rec.get("coverage_pct") is not None:
                    covs_latest.append(latest_rec["coverage_pct"])
                if prev_rec and prev_rec.get("coverage_pct") is not None:
                    covs_prev.append(prev_rec["coverage_pct"])

        mean_cov = round(statistics.mean(covs_latest), 1) if covs_latest else None
        mean_prev = round(statistics.mean(covs_prev), 1) if covs_prev else None
        monthly_change = None
        if mean_cov is not None and mean_prev is not None:
            monthly_change = round(mean_cov - mean_prev, 2)

        target = None
        target_rec = next((t for t in national_targets_tbl if t["country_iso3"] == iso3), None)
        if target_rec:
            target = target_rec.get("target_coverage_pct")

        kpi_rows.append({
            "Country": cname,
            "Coverage (%)": mean_cov if mean_cov is not None else "N/A",
            "Target (%)": target if target is not None else "N/A",
            "Monthly Change (%)": monthly_change if monthly_change is not None else "N/A",
        })

    # Add KPI panel as a table in subplot below map
    headers = ["Country", "Coverage (%)", "Target (%)", "Monthly Change (%)"]
    cells = [ [row[h] for row in kpi_rows] for h in headers ]

    fig.add_trace(go.Table(
        header=dict(
            values=headers,
            fill_color="#1a9850",
            font=dict(color="white", size=14),
            align="center",
        ),
        cells=dict(
            values=cells,
            fill_color="#f7f7f7",
            align="center",
            font=dict(size=12),
        ),
        columnwidth=[100, 80, 80, 100],
        name="KPIs"
    ), row=2, col=1)

    fig.update_layout(
        title_text=f"South America — Childhood Vaccination Coverage ({season_filter.capitalize()} Season) - {latest_month.strftime('%b %Y') if latest_month else 'N/A'}",
        height=900,
        geo=dict(
            scope="south america",
            projection_type="mercator",
            showcountries=True,
            countrycolor="#5b6f8b",
            showcoastlines=True,
            coastlinecolor="#5b6f8b",
            showland=True,
            landcolor="#f7f7f7",
            showocean=True,
            oceancolor="#cfe6ff",
            lataxis=dict(showgrid=True, gridwidth=0.2, gridcolor="#b7c6d6"),
            lonaxis=dict(showgrid=True, gridwidth=0.2, gridcolor="#b7c6d6"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.6)"
        ),
        margin=dict(l=10, r=10, t=60, b=20),
    )

    return fig


if __name__ == "__main__":
    fig = data_visualizer("data2.json")
    import os

    output_dir = os.environ.get("DASH_OUTPUT_PATH", ".")
    html_path = os.path.join(output_dir, "output2.html")
    png_path = os.path.join(output_dir, "screenshot2.png")

    fig.write_html(html_path, full_html=True, include_plotlyjs="cdn")
    print(f"Static HTML exported to {html_path}")

    fig.write_image(png_path, width=1920, height=1000)
    print(f"Screenshot exported to {png_path}")
