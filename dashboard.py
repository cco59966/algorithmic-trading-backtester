"""
Algorithmic Trading Dashboard
Interactive web UI — run with: python dashboard.py
Then open http://localhost:8050 in your browser
"""

from dash import Dash, dcc, html, Input, Output, State, callback_context
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from backtester import (
    fetch_data, STRATEGIES, backtest,
    optimize_portfolio, rsi, macd, bollinger, sma, ema
)

# ── App ──────────────────────────────────────────────────────────────────────

app = Dash(__name__, title="Algo Trading Backtester")

DARK = "#0D1117"
CARD = "#161B22"
BORDER = "#30363D"
ACCENT = "#58A6FF"
GREEN = "#3FB950"
RED = "#F85149"
YELLOW = "#D29922"
PURPLE = "#BC8CFF"
TEXT = "#E6EDF3"
MUTED = "#8B949E"

def card(children, style=None):
    base = {
        "background": CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "8px",
        "padding": "20px",
        "marginBottom": "16px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)

def metric_box(label, value, color=TEXT):
    return html.Div([
        html.Div(label, style={"color": MUTED, "fontSize": "11px", "textTransform": "uppercase",
                               "letterSpacing": "0.08em", "marginBottom": "4px"}),
        html.Div(value, style={"color": color, "fontSize": "22px", "fontWeight": "700",
                               "fontFamily": "'JetBrains Mono', 'Courier New', monospace"}),
    ], style={"background": DARK, "border": f"1px solid {BORDER}", "borderRadius": "6px",
              "padding": "14px 16px", "minWidth": "130px"})

# ── Layout ───────────────────────────────────────────────────────────────────

app.layout = html.Div(style={"background": DARK, "minHeight": "100vh", "color": TEXT,
                              "fontFamily": "'Inter', 'Segoe UI', sans-serif", "padding": "24px"}, children=[

    # Header
    html.Div([
        html.Div([
            html.Span("◈ ", style={"color": ACCENT, "fontSize": "22px"}),
            html.Span("AlgoBacktest", style={"fontSize": "22px", "fontWeight": "700", "color": TEXT}),
            html.Span("  /  Backtester & Portfolio Optimizer",
                      style={"fontSize": "14px", "color": MUTED, "marginLeft": "8px"}),
        ]),
        html.Div("github.com/cco59966", style={"color": MUTED, "fontSize": "12px"}),
    ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center",
              "marginBottom": "28px", "paddingBottom": "16px", "borderBottom": f"1px solid {BORDER}"}),

    # Tabs
    dcc.Tabs(id="tabs", value="backtest", style={"marginBottom": "20px"}, children=[
        dcc.Tab(label="Strategy Backtester", value="backtest",
                style={"background": DARK, "color": MUTED, "border": f"1px solid {BORDER}",
                       "borderRadius": "6px 6px 0 0", "padding": "10px 20px"},
                selected_style={"background": CARD, "color": ACCENT, "border": f"1px solid {BORDER}",
                                "borderBottom": f"2px solid {ACCENT}", "borderRadius": "6px 6px 0 0",
                                "padding": "10px 20px", "fontWeight": "600"}),
        dcc.Tab(label="Portfolio Optimizer", value="optimizer",
                style={"background": DARK, "color": MUTED, "border": f"1px solid {BORDER}",
                       "borderRadius": "6px 6px 0 0", "padding": "10px 20px", "marginLeft": "4px"},
                selected_style={"background": CARD, "color": ACCENT, "border": f"1px solid {BORDER}",
                                "borderBottom": f"2px solid {ACCENT}", "borderRadius": "6px 6px 0 0",
                                "padding": "10px 20px", "fontWeight": "600", "marginLeft": "4px"}),
    ]),

    html.Div(id="tab-content"),
])

# ── Tab renderer ─────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "backtest":
        return html.Div([
            # Controls
            card([
                html.Div([
                    html.Div([
                        html.Label("Ticker", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Input(id="bt-ticker", value="AAPL", type="text",
                                  style={"background": DARK, "color": TEXT, "border": f"1px solid {BORDER}",
                                         "borderRadius": "6px", "padding": "8px 12px", "width": "100px",
                                         "fontSize": "14px", "textTransform": "uppercase"}),
                    ]),
                    html.Div([
                        html.Label("Period", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Dropdown(id="bt-period",
                                     options=[{"label": l, "value": v} for l, v in
                                              [("1 Month","1mo"),("3 Months","3mo"),("6 Months","6mo"),
                                               ("1 Year","1y"),("2 Years","2y")]],
                                     value="1y", clearable=False,
                                     style={"width": "140px", "fontSize": "14px"},
                                     className="dark-dropdown"),
                    ]),
                    html.Div([
                        html.Label("Strategy", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Dropdown(id="bt-strategy",
                                     options=[{"label": k, "value": k} for k in STRATEGIES],
                                     value="RSI Mean Reversion", clearable=False,
                                     style={"width": "220px", "fontSize": "14px"}),
                    ]),
                    html.Div([
                        html.Label("Capital ($)", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Input(id="bt-capital", value=10000, type="number",
                                  style={"background": DARK, "color": TEXT, "border": f"1px solid {BORDER}",
                                         "borderRadius": "6px", "padding": "8px 12px", "width": "110px", "fontSize": "14px"}),
                    ]),
                    html.Div([
                        html.Br(),
                        html.Button("▶  Run Backtest", id="bt-run", n_clicks=0,
                                    style={"background": ACCENT, "color": "#0D1117", "border": "none",
                                           "borderRadius": "6px", "padding": "10px 22px", "fontWeight": "700",
                                           "fontSize": "14px", "cursor": "pointer", "marginTop": "2px"}),
                    ]),
                ], style={"display": "flex", "gap": "20px", "alignItems": "flex-end", "flexWrap": "wrap"}),
            ]),

            # Metrics row
            html.Div(id="bt-metrics"),

            # Charts
            html.Div(id="bt-charts"),
        ])

    else:  # optimizer
        return html.Div([
            card([
                html.Div([
                    html.Div([
                        html.Label("Tickers (comma-separated)", style={"color": MUTED, "fontSize": "12px",
                                                                        "marginBottom": "6px", "display": "block"}),
                        dcc.Input(id="opt-tickers", value="AAPL, MSFT, GOOGL, NVDA, AMZN", type="text",
                                  style={"background": DARK, "color": TEXT, "border": f"1px solid {BORDER}",
                                         "borderRadius": "6px", "padding": "8px 12px", "width": "320px", "fontSize": "14px"}),
                    ]),
                    html.Div([
                        html.Label("Period", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Dropdown(id="opt-period",
                                     options=[{"label": l, "value": v} for l, v in
                                              [("6 Months","6mo"),("1 Year","1y"),("2 Years","2y")]],
                                     value="1y", clearable=False, style={"width": "130px", "fontSize": "14px"}),
                    ]),
                    html.Div([
                        html.Label("Simulations", style={"color": MUTED, "fontSize": "12px", "marginBottom": "6px", "display": "block"}),
                        dcc.Dropdown(id="opt-sims",
                                     options=[{"label": f"{n:,}", "value": n} for n in [1000, 3000, 5000, 10000]],
                                     value=3000, clearable=False, style={"width": "110px", "fontSize": "14px"}),
                    ]),
                    html.Div([
                        html.Br(),
                        html.Button("▶  Optimize", id="opt-run", n_clicks=0,
                                    style={"background": PURPLE, "color": "#0D1117", "border": "none",
                                           "borderRadius": "6px", "padding": "10px 22px", "fontWeight": "700",
                                           "fontSize": "14px", "cursor": "pointer", "marginTop": "2px"}),
                    ]),
                ], style={"display": "flex", "gap": "20px", "alignItems": "flex-end", "flexWrap": "wrap"}),
            ]),

            html.Div(id="opt-results"),
        ])


# ── Backtest Callback ─────────────────────────────────────────────────────────

@app.callback(
    Output("bt-metrics", "children"),
    Output("bt-charts", "children"),
    Input("bt-run", "n_clicks"),
    State("bt-ticker", "value"),
    State("bt-period", "value"),
    State("bt-strategy", "value"),
    State("bt-capital", "value"),
    prevent_initial_call=True,
)
def run_backtest(n, ticker, period, strategy_name, capital):
    ticker = (ticker or "AAPL").upper().strip()
    capital = float(capital or 10000)

    df = fetch_data(ticker, period)
    prices = df['Close'].values
    dates = df['Date'].values

    fn = STRATEGIES[strategy_name]
    signals = fn(prices)
    result = backtest(prices, signals, initial_cash=capital)
    m = result['metrics']
    equity = m['_equity']
    drawdowns = m['_drawdowns']

    # Buy-and-hold baseline
    bh_equity = capital * prices / prices[0]

    # Trade markers
    buys  = [i for i, s in enumerate(signals) if s == 1]
    sells = [i for i, s in enumerate(signals) if s == -1]

    total_r = m['_total_return_raw']
    eq_color = GREEN if total_r >= 0 else RED

    # ── Metrics row ──
    metrics_row = card([
        html.Div([
            metric_box("Total Return", m['Total Return'],
                       GREEN if total_r >= 0 else RED),
            metric_box("vs Buy & Hold", m['Buy & Hold Return'], MUTED),
            metric_box("Sharpe Ratio", m['Sharpe Ratio'],
                       GREEN if m['_sharpe_raw'] > 1 else YELLOW if m['_sharpe_raw'] > 0.5 else RED),
            metric_box("Sortino Ratio", m['Sortino Ratio'], TEXT),
            metric_box("Max Drawdown", m['Max Drawdown'], RED),
            metric_box("Beta", m['Beta'], TEXT),
            metric_box("Alpha (ann.)", m['Alpha (ann.)'], TEXT),
            metric_box("Win Rate", m['Win Rate'], TEXT),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}),
    ])

    # ── Chart 1: Price + signals ──
    fig1 = make_subplots(rows=3, cols=1, shared_xaxes=True,
                         row_heights=[0.55, 0.25, 0.20],
                         vertical_spacing=0.04,
                         subplot_titles=["Price & Signals", "Equity Curve vs Buy & Hold", "Drawdown"])

    fig1.add_trace(go.Scatter(x=dates, y=prices, name="Price", line=dict(color=ACCENT, width=1.5)), row=1, col=1)
    fig1.add_trace(go.Scatter(x=dates[buys],  y=prices[buys],  mode="markers", name="Buy",
                               marker=dict(symbol="triangle-up", size=10, color=GREEN)), row=1, col=1)
    fig1.add_trace(go.Scatter(x=dates[sells], y=prices[sells], mode="markers", name="Sell",
                               marker=dict(symbol="triangle-down", size=10, color=RED)), row=1, col=1)

    # Add strategy-specific indicator overlay
    if "Bollinger" in strategy_name:
        upper, mid, lower = bollinger(prices)
        fig1.add_trace(go.Scatter(x=dates, y=upper, name="Upper BB", line=dict(color=MUTED, width=1, dash="dot")), row=1, col=1)
        fig1.add_trace(go.Scatter(x=dates, y=lower, name="Lower BB", line=dict(color=MUTED, width=1, dash="dot"),
                                   fill='tonexty', fillcolor='rgba(139,148,158,0.08)'), row=1, col=1)
        fig1.add_trace(go.Scatter(x=dates, y=mid, name="Mid BB", line=dict(color=MUTED, width=0.8)), row=1, col=1)

    # Equity
    fig1.add_trace(go.Scatter(x=dates, y=equity, name="Strategy", line=dict(color=eq_color, width=2)), row=2, col=1)
    fig1.add_trace(go.Scatter(x=dates, y=bh_equity, name="Buy & Hold", line=dict(color=MUTED, width=1.5, dash="dash")), row=2, col=1)

    # Drawdown
    fig1.add_trace(go.Scatter(x=dates, y=drawdowns, name="Drawdown",
                               fill='tozeroy', fillcolor='rgba(248,81,73,0.15)',
                               line=dict(color=RED, width=1)), row=3, col=1)

    fig1.update_layout(_chart_layout(f"{ticker} — {strategy_name} Backtest", height=650))
    fig1.update_yaxes(tickprefix="$", row=1, col=1)
    fig1.update_yaxes(tickprefix="$", row=2, col=1)
    fig1.update_yaxes(ticksuffix="%", row=3, col=1)

    # ── Chart 2: Indicator panel ──
    if "RSI" in strategy_name:
        r = rsi(prices)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=dates, y=r, name="RSI (14)", line=dict(color=YELLOW, width=1.5)))
        fig2.add_hline(y=70, line=dict(color=RED, dash="dash", width=1))
        fig2.add_hline(y=30, line=dict(color=GREEN, dash="dash", width=1))
        fig2.add_hline(y=50, line=dict(color=MUTED, dash="dot", width=0.8))
        fig2.add_hrect(y0=70, y1=100, fillcolor=f"rgba(248,81,73,0.08)", line_width=0)
        fig2.add_hrect(y0=0, y1=30,  fillcolor=f"rgba(63,185,80,0.08)", line_width=0)
        fig2.update_layout(_chart_layout("RSI — Relative Strength Index", height=250))
        fig2.update_yaxes(range=[0, 100])

    elif "MACD" in strategy_name:
        ml, sl, hist = macd(prices)
        colors = [GREEN if h >= 0 else RED for h in hist]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=dates, y=hist, name="Histogram", marker_color=colors, opacity=0.6))
        fig2.add_trace(go.Scatter(x=dates, y=ml, name="MACD", line=dict(color=ACCENT, width=1.5)))
        fig2.add_trace(go.Scatter(x=dates, y=sl, name="Signal", line=dict(color=YELLOW, width=1.5)))
        fig2.update_layout(_chart_layout("MACD — Moving Average Convergence Divergence", height=250))
    else:
        fig2 = go.Figure()
        fig2.update_layout(_chart_layout("Bollinger Band Width", height=250))
        upper, mid, lower = bollinger(prices)
        width = upper - lower
        fig2.add_trace(go.Scatter(x=dates, y=width, name="BB Width", line=dict(color=PURPLE, width=1.5),
                                   fill='tozeroy', fillcolor='rgba(188,140,255,0.1)'))

    charts = html.Div([
        dcc.Graph(figure=fig1, config={"displayModeBar": False}),
        dcc.Graph(figure=fig2, config={"displayModeBar": False}),
    ])

    return metrics_row, charts


# ── Optimizer Callback ────────────────────────────────────────────────────────

@app.callback(
    Output("opt-results", "children"),
    Input("opt-run", "n_clicks"),
    State("opt-tickers", "value"),
    State("opt-period", "value"),
    State("opt-sims", "value"),
    prevent_initial_call=True,
)
def run_optimizer(n, tickers_str, period, n_sims):
    tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
    if len(tickers) < 2:
        return html.Div("Enter at least 2 tickers.", style={"color": RED, "padding": "20px"})

    opt = optimize_portfolio(tickers, period, int(n_sims))

    # ── Efficient Frontier ──
    fig = go.Figure()

    # All portfolios (scatter cloud)
    fig.add_trace(go.Scatter(
        x=opt['all_vols'], y=opt['all_returns'],
        mode='markers',
        marker=dict(size=3, color=opt['all_sharpes'], colorscale='Viridis',
                    colorbar=dict(title="Sharpe", thickness=12, len=0.6),
                    opacity=0.6),
        name="Simulated Portfolios",
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<extra></extra>",
    ))

    # 3 optimal points
    markers = [
        ("max_sharpe", "★ Max Sharpe",  YELLOW,  "star",         14),
        ("min_vol",    "▼ Min Vol",     GREEN,   "triangle-down", 12),
        ("max_return", "▲ Max Return",  RED,     "triangle-up",   12),
    ]
    for key, label, color, symbol, size in markers:
        p = opt[key]
        tip = "<br>".join([f"{t}: {w}%" for t, w in p['weights'].items()])
        fig.add_trace(go.Scatter(
            x=[p['vol']], y=[p['return']], mode='markers+text',
            marker=dict(size=size, color=color, symbol=symbol,
                        line=dict(color='white', width=1.5)),
            text=[label], textposition="top right",
            textfont=dict(color=color, size=11),
            name=label,
            hovertemplate=f"<b>{label}</b><br>Return: {p['return']}%<br>Vol: {p['vol']}%<br>Sharpe: {p['sharpe']}<br>{tip}<extra></extra>",
        ))

    fig.update_layout(_chart_layout("Efficient Frontier — Markowitz Portfolio Optimization", height=500))
    fig.update_xaxes(title_text="Annualized Volatility (%)")
    fig.update_yaxes(title_text="Annualized Return (%)")

    # ── Weights charts ──
    weight_figs = []
    for key, label, color in [("max_sharpe","Max Sharpe",YELLOW), ("min_vol","Min Volatility",GREEN), ("max_return","Max Return",RED)]:
        p = opt[key]
        wf = go.Figure(go.Pie(
            labels=list(p['weights'].keys()),
            values=list(p['weights'].values()),
            hole=0.5,
            textinfo='label+percent',
            marker=dict(colors=[ACCENT, GREEN, YELLOW, RED, PURPLE, MUTED][:len(tickers)]),
            textfont=dict(size=12, color=TEXT),
        ))
        wf.update_layout(
            _chart_layout(f"{label}  |  Return {p['return']}%  ·  Vol {p['vol']}%  ·  Sharpe {p['sharpe']}", height=300),
            showlegend=False,
            annotations=[dict(text=label, x=0.5, y=0.5, font_size=13,
                               font_color=color, showarrow=False)],
        )
        weight_figs.append(dcc.Graph(figure=wf, config={"displayModeBar": False},
                                      style={"flex": "1", "minWidth": "250px"}))

    return html.Div([
        dcc.Graph(figure=fig, config={"displayModeBar": False}),
        html.Div(weight_figs, style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
    ])


# ── Shared chart theme ────────────────────────────────────────────────────────

def _chart_layout(title, height=450):
    return dict(
        title=dict(text=title, font=dict(color=TEXT, size=14), x=0.01),
        height=height,
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        font=dict(color=MUTED, size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=BORDER, borderwidth=1,
                    font=dict(color=TEXT, size=11)),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, showgrid=True),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, showgrid=True),
        margin=dict(l=50, r=20, t=45, b=40),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=DARK, bordercolor=BORDER, font_color=TEXT),
    )


# ── CSS injection ─────────────────────────────────────────────────────────────

app.index_string = '''
<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  body { margin: 0; }
  .Select-control { background-color: #0D1117!important; border-color: #30363D!important; color: #E6EDF3!important; }
  .Select-menu-outer { background-color: #161B22!important; border-color: #30363D!important; }
  .Select-option { background-color: #161B22!important; color: #E6EDF3!important; }
  .Select-option:hover, .Select-option.is-focused { background-color: #21262D!important; }
  .Select-value-label { color: #E6EDF3!important; }
  .Select-arrow { border-top-color: #8B949E!important; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0D1117; }
  ::-webkit-scrollbar-thumb { background: #30363D; border-radius: 3px; }
</style>
</head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

if __name__ == "__main__":
    print("\n  ◈ AlgoBacktest Dashboard")
    print("  ─────────────────────────────────────")
    print("  Open your browser → http://localhost:8050")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=False, port=8050)
