
from typing import Dict, List, Any, Tuple
import json
from datetime import datetime
from collections import defaultdict, OrderedDict

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ------------------------------
# Helpers
# ------------------------------

def _parse_date(date_str: str) -> datetime:
    try:
        return datetime.fromisoformat(date_str)
    except Exception:
        # Fallback for strings like "YYYY-MM-01" or with timezone
        try:
            return datetime.strptime(date_str[:10], "%Y-%m-%d")
        except Exception:
            # If completely unparsable, place at epoch
            return datetime(1970, 1, 1)


def _get_table(data: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    # Direct key
    if name in data and isinstance(data[name], list):
        return data[name]
    # Nested under "data" or similar
    for k in ("data", "tables", "table", "datasets"):
        v = data.get(k)
        if isinstance(v, dict) and name in v and isinstance(v[name], list):
            return v[name]
        if isinstance(v, list):
            for t in v:
                if isinstance(t, dict) and t.get("table_name") == name:
                    # common row container keys
                    for rk in ("rows", "data", "records", "values", "items"):
                        if isinstance(t.get(rk), list):
                            return t[rk]
                    # already in a list-of-dicts form
                    if isinstance(t.get("rows"), list):
                        return t["rows"]
    return []


def _month_key(row: Dict[str, Any]) -> Tuple[int, int]:
    d = _parse_date(str(row)) if not isinstance(row, datetime) else row
    return (d.year, d.month)


def _ensure_month_label(dt: datetime) -> str:
    return dt.strftime("%b %y").upper()


def _moving_avg(values: List[float], window: int = 3) -> List[float]:
    if window <= 1:
        return values[:]
    n = len(values)
    out = [None] * n
    csum = 0.0
    q = []
    for i, v in enumerate(values):
        v = 0.0 if v is None else float(v)
        q.append(v)
        csum += v
        if len(q) > window:
            csum -= q.pop(0)
        if len(q) == window:
            out[i] = csum / window
    # forward fill the initial Nones with first available value for a smoother line
    first_val = next((x for x in out if x is not None), None)
    if first_val is not None:
        for i in range(n):
            if out[i] is None:
                out[i] = first_val
    else:
        out = [0.0] * n
    return out


# ------------------------------
# Main function
# ------------------------------

def data_visualizer(path_to_data: str = "data.json") -> None:
    with open(path_to_data, "r", encoding="utf-8") as f:
        raw = json.load(f)

    dim_country_rows = _get_table(raw, "dim_country")
    dim_month_rows = _get_table(raw, "dim_month")
    fact_wind_rows = _get_table(raw, "fact_monthly_wind_generation")
    fact_trade_rows = _get_table(raw, "fact_monthly_crossborder_trade")

    # Build country lookups
    default_palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    ]
    country_meta = {}
    display_order_fallback = {}
    for idx, r in enumerate(dim_country_rows):
        cid = str(r.get("country_id"))
        cname = r.get("country_name") or cid
        color = r.get("color_hex") or default_palette[idx % len(default_palette)]
        order = r.get("display_order")
        try:
            order = int(order)
        except Exception:
            order = idx + 1
        country_meta[cid] = {
            "name": cname,
            "color": color,
            "order": order,
        }
        display_order_fallback[cid] = order

    # Build month lookups and a unified month index used by both charts
    month_index: Dict[str, datetime] = {}
    month_label_map: Dict[str, str] = {}
    for r in dim_month_rows:
        mid = str(r.get("month_id"))
        dt = _parse_date(mid)
        month_index[mid] = dt
        label = r.get("month_label") or _ensure_month_label(dt)
        month_label_map[mid] = label

    # Collect all months present in facts too (in case dim_month is not exhaustive)
    for r in fact_wind_rows + fact_trade_rows:
        if "month_id" in r:
            mid = str(r["month_id"])
            if mid not in month_index:
                dt = _parse_date(mid)
                month_index[mid] = dt
                month_label_map[mid] = _ensure_month_label(dt)

    # Sort months
    sorted_month_ids = [m for m, _ in sorted(month_index.items(), key=lambda kv: kv[1])]
    x_labels = [_ensure_month_label(month_index[mid]) for mid in sorted_month_ids]

    # Country order
    ordered_countries = [cid for cid, _ in sorted(country_meta.items(), key=lambda kv: (kv[1]["order"], kv[0]))]
    if not ordered_countries:
        # Fallback from facts
        inferred = sorted({r.get("country_id") for r in (fact_wind_rows + fact_trade_rows) if r.get("country_id")})
        ordered_countries = inferred
        for i, cid in enumerate(ordered_countries):
            if cid not in country_meta:
                country_meta[cid] = {
                    "name": cid,
                    "color": default_palette[i % len(default_palette)],
                    "order": i + 1,
                }

    # Aggregate wind generation: sum by month,country
    gen_map = defaultdict(float)  # (month,country) -> generation_gwh
    for r in fact_wind_rows:
        mid = str(r.get("month_id"))
        cid = str(r.get("country_id"))
        try:
            val = float(r.get("generation_gwh", 0.0))
        except Exception:
            val = 0.0
        gen_map[(mid, cid)] += val

    # Aggregate trade: net exports by month,country
    trade_map = defaultdict(float)
    for r in fact_trade_rows:
        mid = str(r.get("month_id"))
        cid = str(r.get("country_id"))
        if r.get("net_exports_gwh") is not None:
            try:
                val = float(r.get("net_exports_gwh", 0.0))
            except Exception:
                val = 0.0
        else:
            try:
                exports = float(r.get("exports_gwh", 0.0))
            except Exception:
                exports = 0.0
            try:
                imports = float(r.get("imports_gwh", 0.0))
            except Exception:
                imports = 0.0
            val = exports - imports
        trade_map[(mid, cid)] += val

    # Prepare series per country for both charts
    gen_series_by_country: Dict[str, List[float]] = {}
    trade_series_by_country: Dict[str, List[float]] = {}
    for cid in ordered_countries:
        gen_series = []
        trade_series = []
        for mid in sorted_month_ids:
            gen_series.append(gen_map.get((mid, cid), 0.0))
            trade_series.append(trade_map.get((mid, cid), 0.0))
        gen_series_by_country[cid] = gen_series
        trade_series_by_country[cid] = trade_series

    # Totals per month for moving-average lines
    total_gen_per_month = [sum(gen_series_by_country[cid][i] for cid in ordered_countries) for i in range(len(sorted_month_ids))]
    total_trade_per_month = [sum(trade_series_by_country[cid][i] for cid in ordered_countries) for i in range(len(sorted_month_ids))]

    gen_avg_line = _moving_avg(total_gen_per_month, window=3)
    trade_avg_line = _moving_avg(total_trade_per_month, window=3)

    # ------------------------------
    # Plotly figure construction
    # ------------------------------
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.15,
        subplot_titles=("WIND GENERATION", "CROSS-BORDER NET EXPORTS"),
    )

    # Stacked bars for wind generation (row 1)
    for cid in ordered_countries:
        meta = country_meta[cid]
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=gen_series_by_country[cid],
                name=meta["name"],
                marker_color=meta["color"],
                hovertemplate=f"%{{x}}<br>{meta['name']}: %{{y:,.0f}} GWh<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Moving average line for wind generation
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=gen_avg_line,
            mode="lines",
            name="AVERAGE",
            line=dict(color="#2ecc71", width=3),
            hovertemplate="%{x}<br>3-mo avg: %{y:,.0f} GWh<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Stacked bars for net exports (row 2)
    for cid in ordered_countries:
        meta = country_meta[cid]
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=trade_series_by_country[cid],
                name=meta["name"],
                marker_color=meta["color"],
                hovertemplate=f"%{{x}}<br>{meta['name']}: %{{y:,.0f}} GWh<extra></extra>",
                showlegend=False,  # legend already shown in row 1
            ),
            row=2,
            col=1,
        )

    # Moving average line for trade
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=trade_avg_line,
            mode="lines",
            name="AVERAGE",
            line=dict(color="#2ecc71", width=3),
            hovertemplate="%{x}<br>3-mo avg: %{y:,.0f} GWh<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Layout styling akin to the reference image
    fig.update_layout(
        barmode="relative",  # stacks positives and negatives separately
        bargap=0.25,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0),
        margin=dict(t=90, r=40, b=80, l=70),
        height=720,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Arial, Helvetica, sans-serif"),
    )

    # Axes formatting
    fig.update_yaxes(
        title_text="Wind Generation (GWh)",
        gridcolor="rgba(0,0,0,0.08)", zeroline=True, zerolinewidth=1, zerolinecolor="rgba(0,0,0,0.5)",
        row=1, col=1,
    )
    fig.update_yaxes(
        title_text="Net Exports (GWh)",
        gridcolor="rgba(0,0,0,0.08)", zeroline=True, zerolinewidth=1, zerolinecolor="rgba(0,0,0,0.5)",
        row=2, col=1,
    )
    fig.update_xaxes(title_text="", row=1, col=1)
    fig.update_xaxes(title_text="Month", tickangle=0, row=2, col=1)

    # Footnotes matching the reference style
    note_top = "NOTE: 3-month moving average shown as green line."
    note_bottom = "Data aggregated by country; net exports = exports − imports."
    fig.add_annotation(
        text=note_top,
        xref="paper", yref="paper", x=0.0, y=1.02,
        showarrow=False, font=dict(color="#6e6e6e", size=11),
    )
    fig.add_annotation(
        text=note_bottom,
        xref="paper", yref="paper", x=0.0, y=-0.08,
        showarrow=False, font=dict(color="#6e6e6e", size=11),
    )

    return fig  # Return the figure for further use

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

