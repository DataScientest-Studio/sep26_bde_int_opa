"""Plotly figures for the front-end. Each function takes a DataFrame from api_client and returns a figure.

The colours keep one meaning on every page: green/red = up/down, blue = model, grey = baseline,
orange = what really happened.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP = "#16a34a"
DOWN = "#dc2626"
MODEL = "#3b82f6"
BASELINE = "#94a3b8"
REALIZED = "#f97316"
PENDING = "#cbd5e1"

PIPELINE_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  binance [label="Binance\\nREST API", fillcolor="#e2e8f0"];
  mongo   [label="MongoDB\\nbronze: raw candles", fillcolor="#fde2c8"];
  pg      [label="PostgreSQL\\nsilver: candles\\ngold: features, models,\\npredictions", fillcolor="#dbeafe"];
  airflow [label="Airflow\\nevery 15 min + weekly retrain", fillcolor="#dcfce7"];
  api     [label="FastAPI", fillcolor="#ede9fe"];
  app     [label="Streamlit\\n(this app)", fillcolor="#fef9c3"];
  prom    [label="Prometheus\\nevery 10 s", fillcolor="#fee2e2"];
  grafana [label="Grafana\\nAPI health", fillcolor="#fee2e2"];
  binance -> mongo [label="extract"]; mongo -> pg [label="transform,\\nfeatures"];
  airflow -> mongo [style=dashed, arrowhead=none]; airflow -> pg [style=dashed, label="schedules"];
  pg -> api [label="SQL"]; api -> app [label="HTTP / JSON"];
  api -> prom [label="/metrics"]; prom -> grafana;
}
"""


def _layout(fig, height, **kwargs):
    settings = dict(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(**{**settings, **kwargs})
    return fig


def candle_chart(candles, average_window=None):
    """Candlesticks with the volume below; optional moving average of the close."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=candles["open_time"], open=candles["open"], high=candles["high"], low=candles["low"],
        close=candles["close"], name="Price", increasing_line_color=UP, decreasing_line_color=DOWN), row=1, col=1)
    if average_window:
        fig.add_trace(go.Scatter(
            x=candles["open_time"], y=candles["close"].rolling(average_window).mean(),
            name=f"Average of {average_window} candles", line=dict(color=MODEL, width=1.5)), row=1, col=1)
    colors = np.where(candles["close"] >= candles["open"], UP, DOWN)
    fig.add_trace(go.Bar(x=candles["open_time"], y=candles["volume"], marker_color=colors, name="Volume",
                         showlegend=False), row=2, col=1)
    fig.update_yaxes(title_text="USDT", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return _layout(fig, 540, xaxis_rangeslider_visible=False)


def sparkline(candles):
    """A small close-price line without axes, for the overview cards."""
    rising = len(candles) > 1 and candles["close"].iloc[-1] >= candles["close"].iloc[0]
    fig = go.Figure(go.Scatter(x=candles["open_time"], y=candles["close"], mode="lines",
                               line=dict(color=UP if rising else DOWN, width=2), hovertemplate="%{y:,.2f}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=90, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def direction_chart(history):
    """P(up) per candle; each point coloured by what really happened (grey: not known yet)."""
    outcome = history["realized_up"].map({True: "Went up", False: "Went down"}).fillna("Not known yet")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["open_time"], y=history["predicted"], mode="lines",
                             line=dict(color=MODEL, width=1), opacity=0.35, showlegend=False, hoverinfo="skip"))
    for label, color in (("Went up", UP), ("Went down", DOWN), ("Not known yet", PENDING)):
        part = history[outcome == label]
        if not part.empty:
            fig.add_trace(go.Scatter(x=part["open_time"], y=part["predicted"], mode="markers", name=label,
                                     marker=dict(color=color, size=5), hovertemplate="P(up) %{y:.1%}"))
    fig.add_hline(y=0.5, line=dict(color=BASELINE, dash="dot"), annotation_text="coin flip",
                  annotation_position="bottom right")
    fig.update_yaxes(title_text="Predicted P(up)", tickformat=".0%")
    return _layout(fig, 380)


def hit_rate_chart(rolling, majority_rate=None, window_label="1 day"):
    """Rolling share of correct up/down calls, against a coin flip and the more-common-direction rule."""
    fig = go.Figure(go.Scatter(x=rolling["open_time"], y=rolling["hit_rate"], mode="lines",
                               name=f"Model, correct calls over {window_label}", line=dict(color=MODEL, width=2)))
    fig.add_hline(y=0.5, line=dict(color=BASELINE, dash="dot"), annotation_text="coin flip",
                  annotation_position="bottom right")
    if majority_rate is not None:
        fig.add_hline(y=majority_rate, line=dict(color=REALIZED, dash="dash"),
                      annotation_text="always the more common direction", annotation_position="top left")
    fig.update_yaxes(title_text="Correct calls", tickformat=".0%")
    return _layout(fig, 300)


def volatility_chart(history):
    """Predicted volatility of the next hour against the baseline and what really happened, in % per 15 min."""
    fig = go.Figure()
    series = (("realized_vol", "What really happened", REALIZED, "solid", 2),
              ("predicted", "Model", MODEL, "solid", 2),
              ("baseline", "Baseline: like the last 4 hours", BASELINE, "dot", 1.5))
    for column, name, color, dash, width in series:
        fig.add_trace(go.Scatter(x=history["open_time"], y=history[column] * 100, mode="lines", name=name,
                                 line=dict(color=color, dash=dash, width=width), hovertemplate="%{y:.3f} %"))
    fig.update_yaxes(title_text="Typical 15-min move, %", rangemode="tozero")
    return _layout(fig, 400)


def score_bars(table, task):
    """Test score of each active model next to its baseline (direction: AUC, higher is better;
    volatility: RMSE, lower is better)."""
    rows = table[(table["task"] == task) & table["active"]].sort_values("symbol")
    scale = 100 if task == "volatility" else 1
    fig = go.Figure([
        go.Bar(name="Model", x=rows["symbol"], y=rows["test_score"] * scale, marker_color=MODEL),
        go.Bar(name="Baseline", x=rows["symbol"], y=rows["baseline_score"] * scale, marker_color=BASELINE),
    ])
    if task == "direction":
        fig.update_yaxes(title_text="Test AUC (higher is better)", range=[0.45, 0.6])
    else:
        fig.update_yaxes(title_text="Test RMSE, % (lower is better)", rangemode="tozero")
    fig.update_layout(barmode="group")
    return _layout(fig, 300, hovermode="closest")
