from typing import Any, Dict, List, Optional, Tuple
import json
import math
from datetime import datetime

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# -------------------------------
# helpers to load and transform
# -------------------------------

def _coerce_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, str):
            x = x.strip().replace(",", "")
            if x == "":
                return None
            return float(x)
    except Exception:
        return None
    return None


def _coerce_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        if isinstance(x, int):
            return x
        if isinstance(x, float):
            return int(x)
        if isinstance(x, str):
            x = x.strip()
            if x == "":
                return None
            return int(float(x))
    except Exception:
        return None
    return None


def _coerce_bool(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        lx = x.strip().lower()
        if lx in {"true", "t", "yes", "y", "1"}:
            return True
        if lx in {"false", "f", "no", "n", "0"}:
            return False
    return None


def _get_table(records: Dict[str, Any], table_name: str) -> List[Dict[str, Any]]:
    # Case 1: flat mapping of table_name -> list[dict]
    if isinstance(records, dict) and table_name in records and isinstance(records[table_name], list):
        return [r for r in records[table_name] if isinstance(r, dict)]

    # Case 2: {"tables": [{"table_name": name, "rows"|"data"|"records": [...]}, ...]}
    if isinstance(records, dict) and isinstance(records.get("tables"), list):
        for t in records["tables"]:
            if not isinstance(t, dict):
                continue
            if t.get("table_name") == table_name:
                for key in ("rows", "data", "records", "values"):
                    if isinstance(t.get(key), list):
                        return [r for r in t[key] if isinstance(r, dict)]
                # Some files may put the data directly under the table name key
                if isinstance(t.get(table_name), list):
                    return [r for r in t[table_name] if isinstance(r, dict)]
    return []


def _latest_year(rows: List[Dict[str, Any]], year_key: str = "year") -> Optional[int]:
    ys = sorted({_coerce_int(r.get(year_key)) for r in rows if _coerce_int(r.get(year_key)) is not None})
    return ys[-1] if ys else None


def _build_id_lookup(rows: List[Dict[str, Any]], id_key: str, name_key: str, extra: Optional[List[str]] = None) -> Dict[Any, Dict[str, Any]]:
    extra = extra or []
    out: Dict[Any, Dict[str, Any]] = {}
    for r in rows:
        rid = r.get(id_key)
        if rid is None:
            continue
        entry = {"name": r.get(name_key)}
        for k in extra:
            entry[k] = r.get(k)
        out[rid] = entry
    return out


def _aggregate_market_by_year(rows: List[Dict[str, Any]]) -> Tuple[List[int], List[float], List[float]]:
    # Return years, y_actual, y_forecast (USD Mn)
    # Strategy: prefer NA row per year; if missing, sum US+CA.
    years = sorted({_coerce_int(r.get("year")) for r in rows if _coerce_int(r.get("year")) is not None})
    y_actual: List[float] = []
    y_forecast: List[float] = []
    out_years: List[int] = []

    for y in years:
        year_rows = [r for r in rows if _coerce_int(r.get("year")) == y]
        na_rows = [r for r in year_rows if (r.get("country") or "").upper() == "NA"]
        if na_rows:
            val = _coerce_float(na_rows[0].get("procurement_spend_usd_mn")) or 0.0
            ff = _coerce_bool(na_rows[0].get("forecast_flag"))
        else:
            # sum US + CA
            usca = [r for r in year_rows if (r.get("country") or "").upper() in {"US", "CA"}]
            vals = [_coerce_float(r.get("procurement_spend_usd_mn")) or 0.0 for r in usca]
            val = sum(vals)
            # if any actual exists, treat as actual, else forecast
            flags = [_coerce_bool(r.get("forecast_flag")) for r in usca]
            if flags and any(f is False for f in flags):
                ff = False
            elif flags and all(f is True for f in flags):
                ff = True
            else:
                ff = None
        out_years.append(y)
        if ff is True:
            y_actual.append(0.0)
            y_forecast.append(val)
        else:
            y_actual.append(val)
            y_forecast.append(0.0 if ff is not True else val)
    return out_years, y_actual, y_forecast


def _yoy_growth(rows: List[Dict[str, Any]]) -> Optional[float]:
    # Compute YoY for the latest actual year; if not available, use last two years overall
    years = sorted({_coerce_int(r.get("year")) for r in rows if _coerce_int(r.get("year")) is not None})
    if not years:
        return None

    def _agg_for_year(y: int) -> Tuple[float, Optional[bool]]:
        yr = [r for r in rows if _coerce_int(r.get("year")) == y]
        na = [r for r in yr if (r.get("country") or "").upper() == "NA"]
        if na:
            val = _coerce_float(na[0].get("procurement_spend_usd_mn")) or 0.0
            ff = _coerce_bool(na[0].get("forecast_flag"))
        else:
            usca = [r for r in yr if (r.get("country") or "").upper() in {"US", "CA"}]
            val = sum([_coerce_float(r.get("procurement_spend_usd_mn")) or 0.0 for r in usca])
            flags = [_coerce_bool(r.get("forecast_flag")) for r in usca]
            if flags and any(f is False for f in flags):
                ff = False
            elif flags and all(f is True for f in flags):
                ff = True
            else:
                ff = None
        return val, ff

    actual_years = [y for y in years if _agg_for_year(y)[1] is False]
    if len(actual_years) >= 2:
        y2 = max(actual_years)
        y1_candidates = [y for y in actual_years if y < y2]
        if not y1_candidates:
            return None
        y1 = max(y1_candidates)
    elif len(years) >= 2:
        y2 = years[-1]
        y1 = years[-2]
    else:
        return None

    v2, _ = _agg_for_year(y2)
    v1, _ = _agg_for_year(y1)
    if v1 == 0:
        return None
    return (v2 - v1) / v1


def _cagr(first_val: float, last_val: float, first_year: int, last_year: int) -> Optional[float]:
    n = last_year - first_year
    if n <= 0 or first_val <= 0:
        return None
    try:
        return (last_val / first_val) ** (1.0 / n) - 1.0
    except Exception:
        return None


def _first_last_market(rows: List[Dict[str, Any]]) -> Optional[Tuple[int, float, int, float]]:
    years, y_act, y_fc = _aggregate_market_by_year(rows)
    if not years:
        return None
    vals = [a + f for a, f in zip(y_act, y_fc)]
    return years[0], vals[0], years[-1], vals[-1]


# -------------------------------
# main visualizer
# -------------------------------

def data_visualizer(path_to_data: str = "data.json") -> None:
    with open(path_to_data, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Tables
    t_market = _get_table(data, "market_yearly_spend")
    t_seg = _get_table(data, "dim_adoption_segment")
    t_crit = _get_table(data, "dim_purchase_criteria")
    t_seg_w = _get_table(data, "segment_criteria_weight")
    t_drv = _get_table(data, "dim_price_sensitivity_driver")
    t_imp = _get_table(data, "price_sensitivity_impact")
    t_curve = _get_table(data, "adoption_curve_share")

    # Lookups
    seg_lookup = _build_id_lookup(t_seg, "segment_id", "segment_name", extra=["order_index"])  # id -> {name, order_index}
    crit_lookup = _build_id_lookup(t_crit, "criterion_id", "criterion_name")
    drv_lookup = _build_id_lookup(t_drv, "driver_id", "driver_name", extra=["directionality"])  # id -> {name, directionality}

    # Figure scaffold
    fig = make_subplots(
        rows=3,
        cols=4,
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
        specs=[
            [
                {"type": "xy", "colspan": 2}, None,
                {"type": "xy", "colspan": 2}, None,
            ],
            [
                {"type": "domain"}, {"type": "domain"},
                {"type": "xy", "colspan": 2}, None,
            ],
            [
                {"type": "domain"}, {"type": "xy"},
                {"type": "xy", "colspan": 2}, None,
            ],
        ],
        column_widths=[0.30, 0.20, 0.30, 0.20],
    )

    # ------------------
    # Market Size Outlook
    # ------------------
    years, y_actual, y_forecast = _aggregate_market_by_year(t_market)
    if years:
        fig.add_bar(
            x=years,
            y=y_actual,
            name="Actual",
            marker_color="#2E86DE",
            hovertemplate="%{x}: %{y:.1f} USD Mn<extra></extra>",
            row=1,
            col=1,
        )
        fig.add_bar(
            x=years,
            y=y_forecast,
            name="Forecast",
            marker_color="#74b9ff",
            marker_pattern_shape="/",
            hovertemplate="%{x}: %{y:.1f} USD Mn (Fcst)<extra></extra>",
            row=1,
            col=1,
        )
        fig.update_xaxes(title_text="Year", row=1, col=1)
        fig.update_yaxes(title_text="Market Size (USD Mn)", row=1, col=1)

    # YoY indicator
    yoy = _yoy_growth(t_market)
    yoy_val = 100.0 * yoy if yoy is not None else None
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=yoy_val if yoy_val is not None else 0.0,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 34}},
            title={"text": "YoY growth"},
        ),
        row=2,
        col=1,
    )

    # CAGR indicator and Growth Momentum
    fl = _first_last_market(t_market)
    cagr_val = None
    if fl is not None:
        y0, v0, yN, vN = fl
        cagr_val = _cagr(v0, vN, y0, yN)
        cagr_pct = 100.0 * cagr_val if cagr_val is not None else 0.0
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=cagr_pct,
                number={"suffix": "%", "valueformat": ".2f", "font": {"size": 34}},
                title={"text": f"CAGR {y0}-{yN}"},
            ),
            row=2,
            col=2,
        )
        # Growth momentum classification
        if cagr_val is not None:
            if cagr_val >= 0.10:
                momentum = "ACCELERATING"
                m_color = "#2ecc71"
            elif cagr_val >= 0.03:
                momentum = "STEADY"
                m_color = "#f1c40f"
            else:
                momentum = "SOFTENING"
                m_color = "#e67e22"
        else:
            momentum = "N/A"
            m_color = "#95a5a6"
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=0,
                number={"font": {"size": 1}, "valueformat": ""},
                title={"text": f"<b>{momentum}</b><br>Growth momentum"},
                domain={"x": [0, 1], "y": [0, 1]},
            ),
            row=3,
            col=1,
        )
    
        
        # Add a colored rectangle via shape to emphasize momentum
        # fig.add_shape(
        #     type="rect",
        #     x0=0, x1=1, y0=0, y1=1,
        #     xref="x domain", yref="y domain",
        #     fillcolor=m_color, opacity=0.15, line={"width": 0},
        #     row=3, col=1,
        # )

        # fig.add_shape(
        #     type="line",
        #     xref="x", yref="y",
        #     x0=fig.layout.xaxis.range[0] if fig.layout.xaxis.range else 0,
        #     x1=fig.layout.xaxis.range[1] if fig.layout.xaxis.range else 1,
        #     y0=0, y1=0,
        #     line=dict(color="#dfe6e9", width=2, dash="solid"),
        #     row=1, col=1,
        # )


        # Mini chart: market size growth first vs last
        fig.add_bar(
            x=[str(y0), str(yN)],
            y=[v0, vN],
            marker_color=["#95a5a6", "#2E86DE"],
            showlegend=False,
            row=3,
            col=2,
        )
        diff = vN - v0
        fig.update_xaxes(title_text="Baseline vs Latest", row=3, col=2)
        fig.update_yaxes(title_text="USD Mn", row=3, col=2)
        fig.add_annotation(
            text=f"Growth: {diff:,.1f} Mn",
            x=0.5, y=1.1, xref="x domain", yref="y domain", showarrow=False,
            font={"size": 12, "color": "#2d3436"},
            row=3, col=2,
        )

    # ------------------
    # Key purchase criteria (stacked horizontal by segment)
    # ------------------
    # Choose latest year available in segment_criteria_weight
    if t_seg_w:
        scw_years = sorted({_coerce_int(r.get("effective_year")) for r in t_seg_w if _coerce_int(r.get("effective_year")) is not None})
        scw_latest = scw_years[-1] if scw_years else None
    else:
        scw_latest = None

    segments_ordered: List[Tuple[int, str]] = []
    for sid, meta in seg_lookup.items():
        order = _coerce_int(meta.get("order_index")) or 0
        name = meta.get("name") or f"Segment {sid}"
        segments_ordered.append((order, name, sid))  # type: ignore[arg-type]
    segments_ordered.sort(key=lambda t: t[0])

    crit_ids = list(crit_lookup.keys())
    crit_names = [crit_lookup[cid]["name"] if cid in crit_lookup else f"Criterion {cid}" for cid in crit_ids]
    # color palette for criteria
    crit_colors = [
        "#1abc9c",  # teal
        "#3498db",  # blue
        "#9b59b6",  # purple
        "#e67e22",  # orange
        "#e74c3c",  # red
        "#f1c40f",  # yellow
        "#2ecc71",  # green
        "#8e44ad",  # deep purple
        "#16a085",  # dark teal
        "#34495e",  # slate
    ]

    if segments_ordered and scw_latest is not None:
        seg_names_ordered = [s[1] for s in segments_ordered]
        seg_ids_ordered = [s[2] for s in segments_ordered]
        # build weights matrix [criterion][segment]
        weights_by_crit: List[List[float]] = []
        for cid in crit_ids:
            row_vals: List[float] = []
            for sid in seg_ids_ordered:
                rows = [r for r in t_seg_w if _coerce_int(r.get("effective_year")) == scw_latest and _coerce_int(r.get("segment_id")) == _coerce_int(sid) and _coerce_int(r.get("criterion_id")) == _coerce_int(cid)]
                w = _coerce_float(rows[0].get("weight")) if rows else None
                row_vals.append(w if (w is not None) else 0.0)
            weights_by_crit.append(row_vals)
        # add stacked bars (horizontal)
        for i, (cname, wrow) in enumerate(zip(crit_names, weights_by_crit)):
            fig.add_bar(
                y=seg_names_ordered,
                x=wrow,
                name=cname,
                orientation="h",
                marker_color=crit_colors[i % len(crit_colors)],
                hovertemplate=f"{cname}: %{{x:.2f}}<extra></extra>",
                row=1,
                col=3,
            )
        fig.update_xaxes(title_text="Weight (sums to 1)", row=1, col=3, range=[0, 1])
        fig.update_yaxes(title_text="Adoption segments", row=1, col=3)

    # ------------------
    # Drivers of price sensitivity (impact index)
    # ------------------
    if t_imp:
        imp_years = sorted({_coerce_int(r.get("year")) for r in t_imp if _coerce_int(r.get("year")) is not None})
        imp_latest = imp_years[-1] if imp_years else None
        # prefer country NA, segment_id null
        filtered = [
            r for r in t_imp
            if (imp_latest is None or _coerce_int(r.get("year")) == imp_latest)
            and ((r.get("country") or "").upper() in {"NA", ""})
        ]
        # compute average by driver
        by_driver: Dict[Any, List[float]] = {}
        for r in filtered:
            if r.get("segment_id") not in (None, "", "null"):
                # if segment-specific and we already have all-segment, include but will average
                pass
            did = r.get("driver_id")
            val = _coerce_float(r.get("impact_index"))
            if did is None or val is None:
                continue
            by_driver.setdefault(did, []).append(val)
        avg_list: List[Tuple[str, float]] = []
        for did, vals in by_driver.items():
            if not vals:
                continue
            avg = sum(vals) / len(vals)
            name = drv_lookup.get(did, {}).get("name") or f"Driver {did}"
            avg_list.append((name, avg))
        # top 5 by absolute impact
        avg_list.sort(key=lambda t: abs(t[1]), reverse=True)
        top = avg_list[:5]
        if top:
            names = [t[0] for t in top][::-1]
            values = [t[1] for t in top][::-1]
            colors = ["#d62728" if v > 0 else "#2ecc71" for v in values]
            fig.add_bar(
                x=values,
                y=names,
                orientation="h",
                marker_color=colors,
                showlegend=False,
                hovertemplate="Impact: %{x:.2f}<extra></extra>",
                row=2,
                col=3,
            )
            fig.update_xaxes(title_text="Impact index (-1 to +1)", zeroline=True, zerolinecolor="#95a5a6", row=2, col=3, range=[-1, 1])
            fig.update_yaxes(title_text="Drivers", row=2, col=3)

    # ------------------
    # Adoption lifecycle (curve of share of districts)
    # ------------------
    if t_curve:
        curve_years = sorted({_coerce_int(r.get("year")) for r in t_curve if _coerce_int(r.get("year")) is not None})
        cur_latest = curve_years[-1] if curve_years else None
        rows = [r for r in t_curve if (cur_latest is None or _coerce_int(r.get("year")) == cur_latest) and (r.get("country") or "").upper() in {"NA", ""}]
        pts: List[Tuple[int, float, str]] = []  # (order_index, share, name)
        for r in rows:
            sid = r.get("segment_id")
            seg = seg_lookup.get(sid, {})
            order = _coerce_int(seg.get("order_index")) or 0
            name = seg.get("name") or f"Segment {sid}"
            share = _coerce_float(r.get("share_of_districts")) or 0.0
            pts.append((order, share, name))
        if pts:
            pts.sort(key=lambda t: t[0])
            xvals = [p[0] for p in pts]
            yvals = [p[1] for p in pts]
            labels = [p[2] for p in pts]
            fig.add_trace(
                go.Scatter(
                    x=xvals,
                    y=yvals,
                    mode="lines+markers",
                    line={"shape": "spline", "color": "#7f8c8d", "width": 3},
                    marker={"size": 6, "color": "#7f8c8d"},
                    fill="tozeroy",
                    fillcolor="rgba(127,140,141,0.15)",
                    hovertemplate="%{text}: %{y:.2%}<extra></extra>",
                    text=labels,
                ),
                row=3,
                col=3,
            )
            fig.update_xaxes(
                title_text="Adoption segments",
                tickmode="array",
                tickvals=xvals,
                ticktext=labels,
                row=3,
                col=3,
            )
            fig.update_yaxes(title_text="Share of districts", tickformat=".0%", row=3, col=3)

    # ------------------
    # Titles for each subplot area
    # ------------------
    fig.add_annotation(text="Market Size Outlook (USD Million)", x=0, y=1.16, xref="x domain", yref="y domain", showarrow=False, font={"size": 14, "color": "#2d3436"}, row=1, col=1)
    fig.add_annotation(text="Key purchase criteria (by segment)", x=0, y=1.16, xref="x domain", yref="y domain", showarrow=False, font={"size": 14, "color": "#2d3436"}, row=1, col=3)
    fig.add_annotation(text="Drivers of price sensitivity", x=0, y=1.12, xref="x domain", yref="y domain", showarrow=False, font={"size": 14, "color": "#2d3436"}, row=2, col=3)
    fig.add_annotation(text="Adoption lifecycle", x=0, y=1.12, xref="x domain", yref="y domain", showarrow=False, font={"size": 14, "color": "#2d3436"}, row=3, col=3)

    # Main title
    title_years = [_coerce_int(r.get("year")) for r in t_market if _coerce_int(r.get("year")) is not None]
    if title_years:
        t_min, t_max = min(title_years), max(title_years)
        title = f"North America Electric School Bus Market {t_min}-{t_max}"
    else:
        title = "North America Electric School Bus Market"

    fig.update_layout(
        title=title,
        legend={"orientation": "h", "y": -0.05},
        barmode="stack",
        paper_bgcolor="#f7f9fb",
        plot_bgcolor="#ffffff",
        margin=dict(l=50, r=30, t=70, b=50),
        height=780,
        font=dict(family="Arial, Open Sans, Helvetica, sans-serif", size=12, color="#2d3436"),
    )

    # Decorative divider similar to reference layout
    # fig.add_hline(y=0, line_color="#dfe6e9", line_width=2, opacity=0.7)

    # Show figure
    # fig.show()
    return fig


if __name__ == "__main__":
    # data_visualizer("data.json")
    fig = data_visualizer("data.json")
    import os

    output_dir = os.environ.get("DASH_OUTPUT_PATH", ".")
    html_path = os.path.join(output_dir, "output1.html")
    png_path = os.path.join(output_dir, "screenshot1.png")

    fig.write_html(html_path, full_html=True, include_plotlyjs="cdn")
    print(f"Static HTML exported to {html_path}")
    try:
        fig.write_image(png_path, width=1200, height=780, scale=2)
        print(f"PNG screenshot exported to {png_path}")
    except Exception as e:
        print(f"Failed to export PNG: {e}")
