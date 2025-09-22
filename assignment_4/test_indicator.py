import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(rows=1, cols=1, specs=[[{"type":"domain"}]])

fig.add_trace(
    go.Indicator(
        mode="number",
        value=42,
        number={"font": {"size": 30}},
        title={"text": "Simple Indicator"},
        domain={"x": [0, 1], "y": [0, 1]},
    ),
    row=1,
    col=1
)

fig.show()
