AlgoBacktest — Algorithmic Trading Backtester & Portfolio Optimizer

A professional-grade quantitative finance system built entirely from scratch in Python — featuring a multi-strategy trading engine, realistic trade simulation with market friction, Markowitz Mean-Variance portfolio optimization, and an interactive dark-themed web dashboard.

Table of Contents

Overview
Features
How It Works
Numerical Methods
Performance Metrics
Getting Started
Usage
Dashboard Walkthrough
Project Structure
Resume and Interview Notes


Overview
Most backtesting tutorials call a library function and call it done. This project does the opposite — every indicator, every metric, and every optimization algorithm is implemented from mathematical first principles using only NumPy and Pandas.
The goal was to build something that demonstrates a genuine understanding of quantitative finance and numerical computing, not just the ability to read documentation. The result is a two-file system:

backtester.py — the core engine. Indicators, strategies, trade simulator, Markowitz optimizer, and CLI interface.
dashboard.py — an interactive Dash web app that wraps the engine in a professional dark-themed UI with real-time charts and callbacks.


Features
Strategy Engine — 3 Built-in Trading Strategies
RSI Mean Reversion
Uses the Relative Strength Index to identify exhausted price moves. Enters long when RSI crosses upward through the oversold threshold (30), signaling a likely reversal from selling pressure. Exits when RSI crosses downward through overbought (70). Uses Wilder's smoothed average gain/loss — not a simple moving average — which is the correct implementation used by professional platforms.
MACD Crossover
Tracks momentum shifts using the Moving Average Convergence Divergence indicator. Generates a buy signal when the MACD line (fast EMA minus slow EMA) crosses above the signal line (9-day EMA of MACD), indicating building upward momentum. Sells on the reverse crossover. All three components — MACD line, signal line, and histogram — computed from scratch using the recursive EMA formula.
Bollinger Band Breakout
Identifies mean-reversion opportunities at statistical extremes. Buys when price crosses back above the lower Bollinger Band after a breakdown, sells when price reaches the upper band. Bands are set at ±2 standard deviations from a 20-day SMA, computed with a from-scratch rolling standard deviation.

Backtesting Engine — Realistic Trade Simulation
The backtester simulates real trading conditions rather than assuming perfect execution at closing prices:

Commission modeling — 0.1% per trade deducted from proceeds, matching typical brokerage costs
Slippage modeling — 0.05% price penalty on execution; buys fill slightly higher, sells slightly lower
Position management — tracks cash, share count, and portfolio value at every bar; prevents double-buying or selling without an open position
End-of-period liquidation — any open position is closed at the final bar price to compute true final equity
Lookahead bias protection — signals at time t only use price data through t-1; the trade executes at t. This is the most common mistake in amateur backtests and invalidates results entirely when violated.


Markowitz Portfolio Optimizer — Efficient Frontier
Implements the full Markowitz Mean-Variance framework using Monte Carlo simulation:

Fetches historical price data for each ticker in the portfolio
Computes daily returns and derives the annualized mean return vector and annualized covariance matrix
Samples thousands of random portfolios using Dirichlet-distributed weights (guarantees weights sum to 1.0 and are all non-negative)
For each portfolio computes annualized return, volatility via the quadratic form w^T Σ w, and Sharpe ratio
Identifies three optimal portfolios:

Maximum Sharpe Ratio — best risk-adjusted return
Minimum Volatility — lowest possible portfolio variance
Maximum Return — highest expected annual return regardless of risk



The result is the Efficient Frontier — the curve of portfolios offering the highest possible return for each level of risk. Any portfolio below this curve is suboptimal by definition.

Interactive Web Dashboard
Built with Dash and Plotly. Two tabs, fully interactive, no page reloads.
Tab 1 — Strategy Backtester

Ticker input, period selector, strategy selector, capital input
8-metric performance header with color-coded values
3-panel chart: price with buy/sell markers, equity curve vs buy-and-hold, drawdown
Strategy-specific indicator panel: RSI zones, MACD histogram, or Bollinger width

Tab 2 — Portfolio Optimizer

Comma-separated ticker input, period and simulation count selectors
Efficient Frontier scatter plot with Sharpe-ratio color gradient
Three starred optimal portfolio markers with hover tooltips
Three donut charts showing exact allocation percentages


How It Works
Signal Generation
Each strategy produces a signals array the same length as the price series:

+1 — buy signal
-1 — sell signal
0 — hold

Crossover detection compares values at i and i-1 to catch the exact bar a threshold is crossed.
Trade Execution Loop
for each bar:
    if signal == BUY and no position:
        exec_price = close * (1 + slippage)
        shares = (cash * (1 - commission)) / exec_price
        cash -= shares * exec_price + commission_cost

    elif signal == SELL and in position:
        exec_price = close * (1 - slippage)
        proceeds = shares * exec_price - commission_cost
        cash += proceeds
        shares = 0

    portfolio_value[bar] = cash + shares * close
Portfolio Optimization Loop
for i in range(n_simulations):
    w = Dirichlet(ones)        # random weights summing to 1
    r = w · μ                  # expected return
    σ = sqrt(w^T · Σ · w)     # portfolio volatility
    S = r / σ                  # Sharpe ratio

find argmax(S), argmin(σ), argmax(r)

Numerical Methods
Every formula is implemented directly in NumPy. No financial libraries used.
Exponential Moving Average
α     = 2 / (span + 1)
EMA_t = α · P_t + (1 - α) · EMA_{t-1}
Recursive — each value depends on the previous one. First EMA value is initialized to the first price.
RSI — Wilder's Smoothed Method
ΔP_t = P_t - P_{t-1}
G_t  = ΔP_t  if ΔP_t > 0 else 0
L_t  = -ΔP_t if ΔP_t < 0 else 0

AvgG_t = (AvgG_{t-1} · (n-1) + G_t) / n
AvgL_t = (AvgL_{t-1} · (n-1) + L_t) / n

RS  = AvgG / AvgL
RSI = 100 - (100 / (1 + RS))
Wilder's smoothing weights recent price changes more heavily than a simple average. Using a plain SMA for RSI is a common mistake that produces values different from every professional charting platform.
MACD
MACD Line   = EMA(P, 12) - EMA(P, 26)
Signal Line = EMA(MACD Line, 9)
Histogram   = MACD Line - Signal Line
Bollinger Bands
SMA_t = (1/n) · Σ P_{t-n+1..t}
σ_t   = sqrt((1/n) · Σ (P_i - SMA_t)²)
Upper = SMA_t + 2σ_t
Lower = SMA_t - 2σ_t
Max Drawdown
Peak_t     = max(Equity_0 .. Equity_t)
Drawdown_t = (Equity_t - Peak_t) / Peak_t × 100
Max DD     = min(Drawdown_t)
Beta and Alpha
β = Cov(R_strategy, R_benchmark) / Var(R_benchmark)
α = (R_strategy_mean - β · R_benchmark_mean) × 252 × 100
Portfolio Volatility — Quadratic Form
σ_portfolio = sqrt(w^T · Σ · w)
Where Σ is the N×N annualized covariance matrix. This accounts for correlations between assets — the core insight of Markowitz theory is that combining imperfectly correlated assets reduces total portfolio risk below the weighted average of individual variances.

Performance Metrics
MetricFormulaWhat it tells youTotal Return(Final - Initial) / Initial × 100Raw profit or lossAnnualized Return(Final/Initial)^(1/years) - 1Return normalized to a yearly rateSharpe Ratio(μ / σ) × √252Return per unit of total riskSortino Ratio(μ / σ_downside) × √252Return per unit of downside risk onlyMax Drawdownmin((Equity - Peak) / Peak)Worst peak-to-trough declineBetaCov(strategy, benchmark) / Var(benchmark)Sensitivity to market movesAlphaExcess return after beta adjustmentSkill vs just riding the marketWin Rate% of days with positive returnDay-to-day consistency

Getting Started
Requirements: Python 3.8+
bashpip install -r requirements.txt
Launch the dashboard:
bashpython dashboard.py
Open http://localhost:8050 in your browser.

Usage
Web dashboard:
bashpython dashboard.py
CLI — backtest all 3 strategies on a ticker:
bashpython backtester.py AAPL 1y
python backtester.py NVDA 6mo
python backtester.py TSLA 2y
CLI — optimize a portfolio:
bashpython backtester.py optimize AAPL MSFT GOOGL NVDA AMZN
Python API:
pythonfrom backtester import fetch_data, strategy_rsi, backtest, optimize_portfolio

# Backtest RSI strategy on NVDA
df = fetch_data("NVDA", "1y")
prices = df['Close'].values
signals = strategy_rsi(prices, oversold=30, overbought=70)
result = backtest(prices, signals, initial_cash=10_000)
print(result['metrics'])

# Optimize a 5-stock portfolio
opt = optimize_portfolio(["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN"], period="1y")
print(opt['max_sharpe'])    # Best risk-adjusted allocation
print(opt['min_vol'])       # Lowest risk allocation
print(opt['max_return'])    # Highest return allocation

Dashboard Walkthrough
Strategy Backtester tab:

Enter any valid ticker — AAPL, NVDA, TSLA, SPY, etc.
Select a time period and strategy
Set your starting capital
Click ▶ Run Backtest
Review the 8 performance metrics, price chart with trade markers, equity curve vs buy-and-hold, and drawdown panel

Portfolio Optimizer tab:

Enter 2 to 10 comma-separated tickers
Select a period and number of Monte Carlo simulations
Click ▶ Optimize
Explore the Efficient Frontier — hover any point to see its return, volatility, and Sharpe ratio
Review the 3 optimal allocations in the donut charts below
