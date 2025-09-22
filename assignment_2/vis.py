from typing import Any, Dict, Iterable, List, Optional, Tuple
import json
from datetime import datetime
import math

import plotly.graph_objects as go


def _as_table(data_root: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    # Accept several common layouts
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
        # search list for object with table_name and rows/data/records
        for t in data_root["tables"]:
            if isinstance(t, dict) and t.get("table_name") == name:
                for k in ("rows", "data", "records"):
                    if k in t and isinstance(t[k], list):
                        return t[k]
    return []


def _parse_date(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, (int, float)):
        # epoch seconds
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
    # Accept raw geometry, Feature, or Feature-like dict
    if not isinstance(geom_or_feature, dict):
        return None
    g = geom_or_feature
    if g.get("type") == "Feature":
        feat = g.copy()
        feat.setdefault("properties", {})
        feat["properties"].update(properties)
        feat["id"] = feature_id
        return feat
    # If geometry type
    if g.get("type") in ("Polygon", "MultiPolygon"):
        return {
            "type": "Feature",
            "id": feature_id,
            "properties": properties,
            "geometry": g,
        }
    # If FeatureCollection with a single geometry, collapse to one feature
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
    # Expect fields: tier_id, tier_label, color_hex, min_pct, max_pct
    if tiers_tbl:
        # sort by min_pct if available, otherwise by tier_id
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
    # Fallback default from schema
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
    # if equals top bound, assign last
    last = tiers[-1]
    return last["id"], last["label"], last["color"]


def _normalize_colorscale(colors: List[str]) -> List[List[object]]:
    # Build a stepwise colorscale for discrete categories 0..n-1 with zmin=-0.5, zmax=n-0.5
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


def data_visualizer(path_to_data: str = "data.json") -> None:
    # Load JSON
    with open(path_to_data, "r", encoding="utf-8") as f:
        root = json.load(f)

    countries_tbl = _as_table(root, "countries")
    provinces_tbl = _as_table(root, "provinces_l1")
    cities_tbl = _as_table(root, "cities_major")
    facilities_tbl = _as_table(root, "health_facilities")
    routes_tbl = _as_table(root, "supply_routes")
    monthly_tbl = _as_table(root, "immunization_coverage_monthly")
    tiers_tbl = _as_table(root, "coverage_tiers")

    tiers = _tier_palette_from_table(tiers_tbl)
    tier_id_to_info = {t["id"]: t for t in tiers}

    # Determine latest month available (province-month grain)
    latest_month: Optional[datetime] = None
    for r in monthly_tbl:
        dt = _parse_date(r.get("month"))
        if dt is not None and (latest_month is None or dt > latest_month):
            latest_month = dt

    # Build coverage by province for latest month
    coverage_by_prov: Dict[str, Dict[str, Any]] = {}
    if latest_month is not None:
        for r in monthly_tbl:
            dt = _parse_date(r.get("month"))
            if dt != latest_month:
                continue
            prov = r.get("prov_code")
            if not prov:
                continue
            pct = r.get("coverage_pct")
            tier_id = r.get("coverage_tier_id")
            if tier_id in tier_id_to_info:
                info = tier_id_to_info[tier_id]
                coverage_by_prov[prov] = {
                    "pct": pct,
                    "tier_id": tier_id,
                    "tier_label": info["label"],
                    "color": info["color"],
                }
            else:
                # derive from pct
                assigned = _assign_tier_from_pct(pct, tiers)
                coverage_by_prov[prov] = {
                    "pct": pct,
                    "tier_id": assigned[0],
                    "tier_label": assigned[1],
                    "color": assigned[2],
                }

    # Build GeoJSON FeatureCollection for provinces
    prov_features: List[Dict[str, Any]] = []
    prov_codes_order: List[str] = []
    prov_fill_values: List[int] = []  # numeric tier index 0..n-1; append extra for No data
    tier_labels_order: List[str] = [t["label"] for t in tiers]
    colors_for_scale: List[str] = [t["color"] for t in tiers]

    # Add an extra category for 'No data'
    no_data_index = len(colors_for_scale)
    colors_for_scale.append("#c0c0c0")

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
        # compute z value (tier index)
        info = coverage_by_prov.get(prov_code)
        if info and info.get("tier_id") is not None:
            # map tier id to index in tiers list
            try:
                idx = next(i for i, t in enumerate(tiers) if t["id"] == info["tier_id"])
            except StopIteration:
                idx = no_data_index
        else:
            idx = no_data_index
        prov_fill_values.append(idx)

    # If no geographic data, show a graceful blank figure
    if not prov_features:
        fig = go.Figure()
        title_text = "South America Immunization Coverage by Province"
        if latest_month is not None:
            title_text += f" — {latest_month.strftime('%b %Y')}"
        fig.update_layout(
            title=title_text,
            margin=dict(l=40, r=40, t=80, b=40),
            annotations=[dict(text="No geographic data available to render map.",
                              x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)],
        )
        fig.show()
        return

    prov_fc = _build_feature_collection(prov_features)

    # Choropleth for provinces (categorical via discrete colorscale)
    n_colors = len(colors_for_scale)
    zmin = -0.5
    zmax = n_colors - 0.5
    colorscale = _normalize_colorscale(colors_for_scale)

    hover_texts: List[str] = []
    for i, prov in enumerate(prov_codes_order):
        pr = next((p for p in provinces_tbl if p.get("prov_code") == prov), {})
        prov_name = pr.get("prov_name") or prov
        country = pr.get("country_iso3") or ""
        info = coverage_by_prov.get(prov)
        if info and info.get("pct") is not None:
            hover_texts.append(f"{prov_name} ({country})<br>Coverage: {float(info['pct']):.1f}%<br>Tier: {info.get('tier_label')}")
        else:
            hover_texts.append(f"{prov_name} ({country})<br>No data")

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
        marker_line_color="#b22222",  # muted red borders reminiscent of reference
        name="Coverage tier",
        visible=True,
        showlegend=False,
    )

    fig = go.Figure(data=[choro])

    # Legend entries for coverage tiers (simulate categorical legend)
    for i, (label, color) in enumerate(zip(tier_labels_order + ["No data"], colors_for_scale)):
        fig.add_trace(go.Scattergeo(
            lon=[-60.0], lat=[-25.0],  # dummy off-center point
            mode="markers",
            marker=dict(size=12, color=color, line=dict(width=0, color=color)),
            name=label,
            showlegend=True,
            visible="legendonly",
            hoverinfo="skip",
        ))

    # Major cities layer (capitals prominent)
    if cities_tbl:
        cap_lats, cap_lons, cap_text = [], [], []
        oth_lats, oth_lons, oth_text = [], [], []
        for c in cities_tbl:
            lat, lon = c.get("lat"), c.get("lon")
            if lat is None or lon is None:
                continue
            name = c.get("city_name") or "City"
            text = name
            if c.get("is_capital"):
                cap_lats.append(lat)
                cap_lons.append(lon)
                cap_text.append(text)
            else:
                oth_lats.append(lat)
                oth_lons.append(lon)
                oth_text.append(text)
        if oth_lats:
            fig.add_trace(go.Scattergeo(
                lon=oth_lons, lat=oth_lats, text=oth_text,
                mode="markers",
                marker=dict(size=5, color="#2b2b2b"),
                name="Major cities",
                showlegend=True,
            ))
        if cap_lats:
            fig.add_trace(go.Scattergeo(
                lon=cap_lons, lat=cap_lats, text=cap_text,
                mode="markers+text",
                textposition="top center",
                textfont=dict(size=10, color="#000000"),
                marker=dict(size=8, color="#000000"),
                name="Capitals",
                showlegend=True,
            ))

    # Supply routes (red = primary, gray dotted = others)
    any_primary_added = False
    any_other_added = False
    for r in routes_tbl or []:
        geom = _parse_geojson_str(r.get("geom_line"))
        if not isinstance(geom, dict):
            continue
        lines: List[List[Tuple[float, float]]] = []
        if geom.get("type") == "LineString":
            coords = geom.get("coordinates") or []
            if coords:
                lines.append([(float(x[0]), float(x[1])) for x in coords])
        elif geom.get("type") == "MultiLineString":
            for seg in geom.get("coordinates") or []:
                if seg:
                    lines.append([(float(x[0]), float(x[1])) for x in seg])
        elif geom.get("type") == "Feature":
            g2 = geom.get("geometry") or {}
            if g2.get("type") in ("LineString", "MultiLineString"):
                # recursively parse
                geom2 = {k: v for k, v in g2.items()}
                if geom2.get("type") == "LineString":
                    coords = geom2.get("coordinates") or []
                    if coords:
                        lines.append([(float(x[0]), float(x[1])) for x in coords])
                else:
                    for seg in geom2.get("coordinates") or []:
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
        if (not is_primary) and (not any_other_added):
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
            ))
            showlegend = False  # only first segment shows legend label

    # Map aesthetics reminiscent of the reference style
    title_text = "South America — Immunization Coverage by Province"
    if latest_month is not None:
        title_text += f" (Latest: {latest_month.strftime('%b %Y')})"

    fig.update_layout(
        title=title_text,
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.6)"),
        geo=dict(
            scope="south america",
            projection=dict(type="mercator"),
            resolution=50,
            showcoastlines=True,
            coastlinecolor="#5b6f8b",
            showsubunits=False,
            showcountries=True,
            countrycolor="#5b6f8b",
            showocean=True,
            oceancolor="#cfe6ff",
            showlakes=True,
            lakecolor="#cfe6ff",
            showrivers=False,
            showland=True,
            landcolor="#f7f7f7",
            bgcolor="#ffffff",
            lataxis=dict(showgrid=True, gridwidth=0.2, gridcolor="#b7c6d6"),
            lonaxis=dict(showgrid=True, gridwidth=0.2, gridcolor="#b7c6d6"),
        ),
    )

    # fig.show()
# if __name__ == "__main__":
#     data_visualizer(path_to_data="data.json")   

    return fig
if __name__ == "__main__":
    fig = data_visualizer("data.json")  # Call the function and capture the figure
    import os

    output_dir = os.environ.get("DASH_OUTPUT_PATH", ".")
    html_path = os.path.join(output_dir, "output.html")
    png_path = os.path.join(output_dir, "screenshot.png")

    # Export HTML
    fig.write_html(html_path, full_html=True, include_plotlyjs="cdn")
    print(f"Static HTML exported to {html_path}")

    # Export PNG
    fig.write_image(png_path, width=1920, height=1000)
    print(f"Screenshot exported to {png_path}")

