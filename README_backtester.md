# Algorithmic Trading Backtester & Portfolio Optimizer

A professional-grade quantitative finance system built from scratch in Python — featuring a multi-strategy backtester, realistic trade simulation, and Markowitz Mean-Variance portfolio optimization with an interactive web dashboard.

## Features

### Strategy Engine
- **RSI Mean Reversion** — buys when RSI crosses up through oversold (30), sells at overbought (70)
- **MACD Crossover** — buys on MACD line crossing above signal line, sells on crossing below
- **Bollinger Band Breakout** — enters on bounce off lower band, exits at upper band

### Backtesting Engine
- Realistic trade simulation with **commission costs** (0.1%) and **price slippage** (0.05%)
- Full equity curve tracking with position management
- Protection against lookahead bias — signals only use data available at time of trade

### Performance Metrics (computed from scratch)
- **Sharpe Ratio** — risk-adjusted return (annualized)
- **Sortino Ratio** — downside-deviation-adjusted return
- **Max Drawdown** — largest peak-to-trough decline
- **Beta & Alpha** — vs buy-and-hold benchmark
- **Win Rate**, Annualized Return, Total Return

### Portfolio Optimizer (Markowitz)
- Monte Carlo simulation of 1,000–10,000 random portfolios
- Plots the **Efficient Frontier** — the curve of mathematically optimal allocations
- Identifies 3 optimal portfolios: **Max Sharpe**, **Min Volatility**, **Max Return**
- Covariance matrix computed from scratch using NumPy

### Interactive Dashboard
- Dark-themed web UI built with Dash + Plotly
- Live equity curve vs buy-and-hold overlay
- Trade entry/exit markers on price chart
- Drawdown visualization
- Efficient Frontier scatter plot with color-coded Sharpe ratios
- Donut charts for each optimal portfolio allocation

## Getting Started

```bash
pip install -r requirements.txt
```

**Run the web dashboard (recommended):**
```bash
python dashboard.py
```
Then open **http://localhost:8050** in your browser.

**CLI — backtest all 3 strategies:**
```bash
python backtester.py AAPL 1y
python backtester.py NVDA 6mo
```

**CLI — optimize a portfolio:**
```bash
python backtester.py optimize AAPL MSFT GOOGL NVDA AMZN
```

## Project Structure

```
algo-backtester/
├── backtester.py      # Core engine: indicators, strategies, optimizer
├── dashboard.py       # Interactive Dash web UI
├── requirements.txt
├── output/            # Saved charts (auto-created)
└── README.md
```

## Numerical Methods

| Technique | Implementation |
|---|---|
| Markowitz optimization | Monte Carlo random weight sampling + covariance matrix |
| Sharpe / Sortino | Annualized from daily returns, from scratch |
| Max Drawdown | Peak tracking via cumulative maximum |
| Beta | OLS covariance formula: Cov(strategy, benchmark) / Var(benchmark) |
| RSI | Wilder's smoothed average gain/loss |
| EMA | Recursive: α·P + (1−α)·EMA_prev |
| Bollinger Bands | Rolling std dev around SMA, from scratch |
