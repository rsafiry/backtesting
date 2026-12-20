# Moving-average backtester

Compare a long-only moving-average strategy with buying and holding the same asset. Both accounts start with the same cash on the same date. The chart marks fills on the strategy's closing balance.

![SPY strategy and buy-and-hold balances and drawdowns, 2015–2024](output.png)

## Run the example

Use Python 3.10 or newer. From the repository directory on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python backtesting.py SPY --start 2015-01-01 --end 2025-01-01 \
    --cash 10000 --commission-bps 1 --slippage-bps 2 --output results
```

Run `python backtesting.py` for prompts, or add `--plot` to a command to open the chart. Use `--help` for all options.

## Trading rules

- At each close, compare the last 50 closes with the last 200 using simple averages. Enter at the next open if the fast average is higher. Exit at the next open if it falls to or below the slow average. A continuing signal leaves the position unchanged. Use `--fast` and `--slow` to change the windows.
- The start date is inclusive and the end date is exclusive. Downloads include earlier prices to warm up the averages. If history is short, both accounts wait for a complete signal and the next open. The report shows the actual dates tested.
- Starting cash defaults to 1,000,000. Each entry uses all available cash, including fees. Set `--allocation 0.25` to spend 25% instead. Buy & hold always invests 100% at the first eligible open.
- Both accounts allow fractional shares. Commission applies to the value traded. Slippage raises the buy price and lowers the sell price. Both default to zero. One basis point is 0.01%.
- Idle cash earns zero. The last close values any open position without a forced sale. Total P&L includes open positions. Win rate and mean trade return cover completed round trips after costs.

## Inspect or replay a run

`--output results` writes the chart and five CSVs. Reusing a directory replaces its report files.

| File | Contents |
| --- | --- |
| `prices.csv` | Adjusted opens and closes, including warm-up history |
| `equity.csv` | Daily target from the previous close, cash, shares, both balances, returns and drawdowns |
| `trades.csv` | Fill date, signed quantity, execution price, fees, slippage and realized results on exits |
| `summary.csv` | Side-by-side performance and trading statistics |
| `yearly.csv` | Compounded returns by calendar year, including partial years |

Yahoo Finance can revise adjusted prices. To replay the example offline, use the saved prices and the same start date and settings.

```sh
python backtesting.py --csv results/prices.csv --start 2015-01-01 \
    --cash 10000 --commission-bps 1 --slippage-bps 2 --output results/replay
```

For your own CSV, provide `Date` (YYYY-MM-DD), `Open` and `Close` in ascending order, one row per session. Use the same adjustment basis for both prices. The engine does not fill missing sessions or separately credit dividends.

## Metrics

Daily returns use closing equity, starting from the initial cash balance. Drawdown is the percentage below the highest balance so far, including starting cash. Annualized growth uses 252 sessions per year and is shown after 252 observations. Volatility uses the sample standard deviation of daily returns scaled by √252. Sharpe uses the mean daily excess return divided by daily volatility, scaled by √252. Set `--risk-free-rate 0.04` for a 4% annual rate in that calculation. Undefined statistics appear as `n/a` or empty CSV cells.

## Custom signals

Supply a `signal` column in Python to replace the moving averages. Use `1` for long and `0` or `-1` for cash. Compute each signal using only information available by that close. The engine applies the one-session delay.

```python
from pathlib import Path

from backtesting import BacktestingEngine, load_csv

prices = load_csv(Path("results/prices.csv"))
prices["signal"] = (prices["Close"] > prices["Close"].shift(20)).astype(int)
engine = BacktestingEngine(prices, symbol="SPY", initial_cash=10_000)
history = engine.run_backtest(start="2015-01-01")
print(engine.summary)
```

Run the offline tests with `python -m unittest discover -v`.
