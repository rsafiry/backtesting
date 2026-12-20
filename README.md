# Market timing backtester

When a strategy goes to cash, which moves does it miss? This single-asset backtester separates moves during the trading day from moves between the close and the next open. It also checks how the same trading schedule would have fared on different dates.

Use the built-in moving-average crossover or supply your own daily signals. Each run compares the strategy with buying and holding the same asset.

## Run a backtest

Use Python 3.10 or newer. From the repository directory on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python backtesting.py SPY --start 2015-01-01 --end 2025-01-01 \
    --cash 10000 --commission-bps 1 --slippage-bps 2 --output results
```

Open **`results/report.html`** in a browser. The report works offline. Inspect daily balances with the pointer or arrow keys, switch to drawdown, or rank the cash periods by their effect on the ending balance. Use `--plot` for a separate chart window. Running `python backtesting.py` without arguments starts the prompts.

## What the SPY example shows

The 50/200 strategy spent 485 sessions in cash. Just one stretch, from the April 1 open to the July 7 open in 2020, explained about **49% of its shortfall** against buy & hold. Sitting out the intraday moves helped by $235 at the final close. Missing the overnight moves cost $6,007 on the same basis.

The strategy beat 348 of 2,025 distinct shifts of its schedule. Each shift kept the same number of sessions invested and the same number of buys and sells. These comparisons use the full historical path and overlap each other. Treat the rank as a description of this sample.

![SPY timing report with balances, cash periods, attribution and the distribution of shifted schedules](output.png)

## Local data and replay

```sh
# Recreate a saved run with its original prices, signal settings and costs.
python backtesting.py --replay results --output results/replay

# Change the windows on the same prices, keeping the same evaluation start.
python backtesting.py --csv results/prices.csv --symbol SPY --start 2015-01-01 \
    --fast 20 --slow 100 --cash 10000 --commission-bps 1 --slippage-bps 2

# Run the included five-row example without a network connection.
python backtesting.py --signals examples/overnight.csv --cash 1000 --output results/example
```

- `--csv` reads `Date,Open,Close` for the built-in strategy. Use one row per session, in ascending order, with dates in YYYY-MM-DD format. Apply the same adjustments to both prices.
- `--signals` also reads a `signal` column. Use `1` for long and `0` or `-1` for cash. A signal belongs to the close when you could first know it. The engine handles the delay to the next open.
- `--replay` reads `run.json` and verifies the saved `prices.csv` before running. Use it to avoid changes to historical prices from the data provider. To change assumptions, use `--csv` or `--signals` instead.

## Execution assumptions

- The fast average must exceed the slow average to hold shares. Defaults are 50 and 200 sessions. A continuing signal leaves the position unchanged.
- Start is inclusive and end is exclusive. Downloads use adjusted daily Yahoo Finance prices and include warm-up history. Both accounts start at the first eligible open. Check the reported dates when comparing different windows or newly listed assets.
- Starting cash defaults to 1,000,000. The strategy spends all available cash on entry, including fees. Use `--allocation 0.25` to spend 25% instead. Buy & hold always invests 100% at the first eligible open.
- Both accounts allow fractional shares. Commission applies to the value traded. Slippage raises the buy price and lowers the sell price. Both default to zero. One basis point is 0.01%.
- Idle cash earns zero. The last close values open positions without forcing a sale. The model ignores taxes, missing sessions and market impact beyond the specified slippage. It does not separately credit dividends.

See [Methods](METHODS.md) for the attribution identity, a hand calculation, how shifts are matched, and the performance formulas.

## Files and Python API

Reusing an output directory replaces its report files.

| Output | Contents |
| --- | --- |
| `report.html`, `performance.png` | Interactive report and static chart |
| `run.json`, `prices.csv` | Settings, first trading date, price checksum and inputs including warm-up |
| `equity.csv`, `trades.csv` | Daily account history and signed fills with costs and realized results |
| `summary.csv`, `yearly.csv` | Performance statistics and compounded returns by calendar year |
| `attribution.csv`, `cash_periods.csv` | Daily contributions to the ending gap and each period out of the market |
| `rotations.csv` | Session offset, ending balance and total return for every matched shift |

```python
from pathlib import Path

from backtesting import BacktestingEngine, load_csv
from report import TimingStudy

prices = load_csv(Path("results/prices.csv"))
prices["signal"] = (prices["Close"] > prices["Close"].shift(20)).astype(int)
engine = BacktestingEngine(prices, symbol="SPY", initial_cash=10_000)
history = engine.run_backtest(start="2015-01-01")
study = TimingStudy(engine)
print(study.attribution.periods.nlargest(3, "impact"))
print(study.rotations["total_return"].describe())
```

Run `python backtesting.py --help` for all options and `python -m unittest discover -v` for the offline test suite.
