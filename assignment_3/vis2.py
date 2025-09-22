from typing import Any, Dict, List, Optional, Tuple
import json
import math
from datetime import datetime
import os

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
    if isinstance(records, dict) and table_name in records and isinstance(records[table_name], list):
        return [r for r in records[table_name] if isinstance(r, dict)]

    if isinstance(records, dict) and isinstance(records.get("tables"), list):
        for t in records["tables"]:
            if not isinstance(t, dict):
                continue
            if t.get("table_name") == table_name:
                for key in ("rows", "data", "records", "values"):
                    if isinstance(t.get(key), list):
                        return [r for r in t[key] if isinstance(r, dict)]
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
            usca = [r for r in year_rows if (r.get("country") or "").upper() in {"US", "CA"}]
            vals = [_coerce_float(r.get("procurement_spend_usd_mn")) or 0.0 for r in usca]
            val = sum(vals)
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

# 

def data_visualizer(path_to_data: str = "data.json"):
    # ------------------
    # Load JSON safely
    # ------------------
    try:
        with open(path_to_data, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        data = {}

    # ------------------
    # Safely get datasets
    # ------------------
    df_market = data.get("market_size") or data.get("market") or []
    df_criteria = data.get("criteria_weights") or []
    df_price_impact = data.get("price_impact") or []
    df_price_drivers = data.get("price_drivers") or []
    df_adoption = data.get("adoption_curve") or []
    df_momentum = data.get("momentum") or {"value": 0, "label": "Unknown"}

    # ------------------
    # Subplot grid
    # ------------------
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Market Yearly Spend",
            "Purchase Criteria Weight",
            "Drivers of Price Sensitivity (Impact Index)",
            "Adoption Curve Share",
            "Momentum Classification",
            ""
        ],
        specs=[
            [{"type": "xy"}, {"type": "domain"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "domain"}, {"type": "xy"}],
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.12
    )

    # ------------------
    # 1. Market Yearly Spend
    # ------------------
    if df_market:
        years = [d.get("year", "Unknown") for d in df_market]
        spends = [d.get("spend", 0) for d in df_market]
        fig.add_trace(
            go.Bar(x=years, y=spends, name="Market Spend", marker_color="steelblue"),
            row=1, col=1
        )
    else:
        print("Warning: Market data is empty.")

    # ------------------
    # 2. Purchase Criteria Weight
    # ------------------
    if df_criteria:
        labels = [d.get("criteria", "Unknown") for d in df_criteria]
        values = [d.get("weight", 0) for d in df_criteria]
        fig.add_trace(
            go.Pie(labels=labels, values=values, hole=0.3, name="Criteria Weight"),
            row=1, col=2
        )
    else:
        print("Warning: Criteria data is empty.")

    # ------------------
    # 3. Drivers of Price Sensitivity
    # ------------------
    if df_price_impact and df_price_drivers:
        df_price_impact = [
            {
                **impact,
                "driver_name": next(
                    (d.get("driver_name", "Unknown") for d in df_price_drivers
                     if d.get("driver_id") == impact.get("driver_id")),
                    "Unknown"
                )
            }
            for impact in df_price_impact
        ]
        x_vals = [d.get("impact_index", 0) for d in df_price_impact]
        y_labels = [d.get("driver_name", "Unknown") for d in df_price_impact]
        fig.add_trace(
            go.Bar(x=x_vals, y=y_labels, orientation="h", marker_color="teal", name="Impact Index"),
            row=2, col=1
        )
    else:
        print("Warning: Price impact or drivers data is empty.")

    # ------------------
    # 4. Adoption Curve Share
    # ------------------
    if df_adoption:
        x_vals = [d.get("year", "Unknown") for d in df_adoption]
        y_vals = [d.get("share", 0) for d in df_adoption]
        fig.add_trace(
            go.Scatter(x=x_vals, y=y_vals, mode="lines+markers",
                       line=dict(color="darkorange", width=3),
                       name="Adoption Share"),
            row=2, col=2
        )
    else:
        print("Warning: Adoption curve data is empty.")

    # ------------------
    # 5. Momentum Classification
    # ------------------
    momentum_value = df_momentum.get("value", 0)
    momentum_label = df_momentum.get("label", "Unknown")
    color_map = {"High": "green", "Medium": "orange", "Low": "red"}
    m_color = color_map.get(momentum_label, "gray")

    fig.add_trace(
        go.Indicator(
            mode="number+gauge+delta",
            value=momentum_value,
            title={"text": f"Momentum ({momentum_label})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": m_color},
                "steps": [
                    {"range": [0, 33], "color": "red"},
                    {"range": [33, 66], "color": "orange"},
                    {"range": [66, 100], "color": "green"},
                ],
            },
        ),
        row=3, col=1
    )

    # ------------------
    # Layout
    # ------------------
    fig.update_layout(
        height=1000,
        width=1400,
        title_text="School Bus Market Dashboard",
        showlegend=True,
        template="plotly_white"
    )

    return fig

# ------------------
# Main execution
# ------------------
if __name__ == "__main__":
    fig = data_visualizer("data.json")

    output_dir = os.environ.get("DASH_OUTPUT_PATH", ".")
    os.makedirs(output_dir, exist_ok=True)
    html_path = os.path.join(output_dir, "output2.html")
    png_path = os.path.join(output_dir, "screenshot2.png")

    fig.write_html(html_path, full_html=True, include_plotlyjs="cdn")
    print(f"Static HTML exported to {html_path}")

    fig.write_image(png_path, width=1920, height=1000)
    print(f"Screenshot exported to {png_path}")

    # Interactive view for testing
    # fig.show()