"""Run a moving-average backtest on Yahoo Finance or local daily prices."""

import argparse
import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from engine import BacktestingEngine
from report import save_report


def _date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except ValueError:
        pass
    raise ValueError(f"Expected a date in YYYY-MM-DD format, got {value!r}.")


def load_market_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download adjusted daily prices for one ticker, excluding the end date."""
    import yfinance as yf

    symbol = symbol.strip().upper()
    if not symbol or "," in symbol or len(symbol.split()) != 1:
        raise ValueError("Enter a single ticker.")
    if _date(start_date) >= _date(end_date):
        raise ValueError("Start must precede end.")
    try:
        data = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=15,
        )
    except Exception as exc:
        raise ValueError(f"Could not download {symbol}: {exc}") from exc
    if data is None or data.empty:
        raise ValueError(
            f"No prices for {symbol}. Check the ticker, dates and connection."
        )
    if isinstance(data.columns, pd.MultiIndex):
        if data.columns.nlevels != 2 or data.columns.get_level_values(1).nunique() != 1:
            raise ValueError("Expected prices for exactly one ticker.")
        data = data.droplevel(1, axis=1)
    data.attrs["symbol"] = symbol
    return data


def load_csv(path: Path) -> pd.DataFrame:
    fields = ["Date", "Open", "Close"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if any(header.count(field) != 1 for field in fields):
            raise ValueError("CSV needs exactly one Date, Open and Close column.")
    data = pd.read_csv(path, usecols=fields, converters={"Open": float, "Close": float})
    data["Date"] = pd.to_datetime(data["Date"], format="%Y-%m-%d")
    if data["Date"].isna().any():
        raise ValueError("Each row needs a date.")
    return data.set_index("Date")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Compare a daily SMA strategy with buy & hold.",
        epilog="Defaults: 50/200 sessions, 1,000,000 starting cash, fully invested on entry. Costs and risk-free rate default to zero.",
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("ticker", nargs="?", help="Yahoo Finance symbol")
    source.add_argument("--csv", type=Path, help="local Date,Open,Close prices")
    cli.add_argument(
        "--start",
        type=_date,
        help="first trading date (YYYY-MM-DD), required for downloads",
    )
    cli.add_argument(
        "--end",
        type=_date,
        help="exclusive end (YYYY-MM-DD), defaults to today for downloads",
    )
    cli.add_argument(
        "--fast", type=int, default=50, help="short SMA window in sessions"
    )
    cli.add_argument(
        "--slow", type=int, default=200, help="long SMA window in sessions"
    )
    cli.add_argument("--cash", type=float, default=1_000_000, help="starting cash")
    cli.add_argument(
        "--allocation",
        type=float,
        default=1.0,
        help="fraction of cash spent per entry, including fees",
    )
    cli.add_argument(
        "--commission-bps",
        type=float,
        default=0,
        help="commission per fill in basis points",
    )
    cli.add_argument(
        "--slippage-bps",
        type=float,
        default=0,
        help="adverse price movement per fill in basis points",
    )
    cli.add_argument(
        "--risk-free-rate",
        type=float,
        default=0,
        help="annual rate for Sharpe, e.g. 0.04 for 4%%",
    )
    cli.add_argument(
        "--output", type=Path, help="write CSVs and chart to this directory"
    )
    cli.add_argument("--plot", action="store_true", help="open an interactive chart")
    return cli


def main(argv=None):
    cli = parser()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        try:
            argv = [
                input("Ticker: ").strip(),
                "--start",
                input("Start date (YYYY-MM-DD): ").strip(),
                "--end",
                input("End date (YYYY-MM-DD, exclusive): ").strip(),
                "--plot",
            ]
        except EOFError:
            cli.error("Specify a ticker and --start, or use --csv.")
    args = cli.parse_args(argv)
    if not 0 < args.fast < args.slow:
        cli.error("Windows must satisfy 0 < fast < slow.")
    if args.ticker is not None:
        if not args.ticker.strip():
            cli.error("Enter a ticker.")
        if not args.start:
            cli.error("--start is required when downloading prices.")
        args.end = args.end or date.today()
    if args.start and args.end and args.start >= args.end:
        cli.error("--start must precede --end.")

    try:
        if args.csv:
            symbol = args.csv.stem
            prices = load_csv(args.csv)
        else:
            symbol = args.ticker.strip().upper()
            # Allow for weekends and holidays. The engine counts actual observations.
            warmup = args.start - timedelta(days=2 * args.slow + 14)
            prices = load_market_data(symbol, warmup.isoformat(), args.end.isoformat())
        if args.end:
            prices = prices.loc[prices.index < pd.Timestamp(args.end)]
        engine = BacktestingEngine(
            prices,
            symbol=symbol,
            initial_cash=args.cash,
            fast=args.fast,
            slow=args.slow,
            allocation=args.allocation,
            commission_bps=args.commission_bps,
            slippage_bps=args.slippage_bps,
            risk_free_rate=args.risk_free_rate,
        )
        engine.run_backtest(start=args.start)
        engine.print_portfolio_summary()
        if args.output:
            save_report(engine, args.output, args.csv)
            print(f"Saved results to {args.output}")
        if args.plot:
            engine.plot_portfolio_value()
    except (OSError, ValueError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
