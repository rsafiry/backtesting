"""Backtest moving averages or custom signals on daily prices."""

import argparse
import csv
import sys
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

import pandas as pd

from engine import BacktestingEngine
from report import TimingStudy, save_report
from snapshot import PARAMETERS, read_snapshot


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
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.hasnans:
        raise ValueError(f"Invalid trading dates for {symbol}.")
    # Compare calendar dates in the exchange's local time, including before --end.
    data = data.set_axis(data.index.tz_localize(None).normalize())
    data.attrs["symbol"] = symbol
    return data


def load_csv(path: Path, *, signals: bool = False) -> pd.DataFrame:
    """Read whole rows before selecting columns so extra fields cannot shift prices."""
    fields = ["Date", "Open", "Close"]
    if signals:
        fields.append("signal")
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            for field in fields:
                if header.count(field) != 1:
                    raise ValueError(f"Expected exactly one {field} column.")
            columns = [header.index(field) for field in fields]
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"Expected {len(header)} fields, got {len(row)}.")
                day, *values = (row[i] for i in columns)
                session = _date(day)
                if records and session <= records[-1][0]:
                    raise ValueError("Dates must be unique and in ascending order.")
                numbers = [float(value) for value in values]
                if not all(isfinite(price) and price > 0 for price in numbers[:2]):
                    raise ValueError("Open and Close must be positive, finite prices.")
                if signals and numbers[2] not in {-1, 0, 1}:
                    raise ValueError("Expected signal 1 (long), 0 or -1 (cash).")
                records.append((session, *numbers))
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    data = pd.DataFrame.from_records(records, columns=fields)
    data["Date"] = pd.to_datetime(data["Date"])
    return data.set_index("Date")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Compare a daily SMA strategy or custom signals with buy & hold.",
        epilog="Defaults: 50/200 sessions, 1,000,000 starting cash, fully invested on entry. Costs and risk-free rate default to zero.",
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("ticker", nargs="?", help="Yahoo Finance symbol")
    source.add_argument("--csv", type=Path, help="local Date,Open,Close prices")
    source.add_argument(
        "--signals",
        type=Path,
        help="local Date,Open,Close,signal CSV (1 long, 0 or -1 cash)",
    )
    source.add_argument(
        "--replay",
        type=Path,
        metavar="DIRECTORY",
        help="repeat a saved run offline (accepts only --plot and --output)",
    )
    cli.add_argument(
        "--symbol", help="label for --csv or --signals (default: file stem)"
    )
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
    cli.add_argument("--fast", type=int, help="short SMA window in sessions")
    cli.add_argument("--slow", type=int, help="long SMA window in sessions")
    cli.add_argument("--cash", type=float, help="starting cash")
    cli.add_argument(
        "--allocation",
        type=float,
        help="fraction of cash spent per entry, including fees",
    )
    cli.add_argument(
        "--commission-bps",
        type=float,
        help="commission per fill in basis points",
    )
    cli.add_argument(
        "--slippage-bps",
        type=float,
        help="adverse price movement per fill in basis points",
    )
    cli.add_argument(
        "--risk-free-rate",
        type=float,
        help="annual rate for Sharpe, e.g. 0.04 for 4%%",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="write the offline report, chart, CSVs and replay settings here",
    )
    cli.add_argument("--plot", action="store_true", help="open an interactive chart")
    return cli


def _restore(args):
    overrides = ("symbol", "start", "end", "fast", "slow", *PARAMETERS)
    if any(getattr(args, key) is not None for key in overrides):
        raise ValueError("--replay accepts only --plot and --output.")
    if args.output and args.output.resolve() == args.replay.resolve():
        raise ValueError("Choose a different output directory for the replay.")
    run = read_snapshot(args.replay)
    args.start = _date(run["start"])
    args.symbol = run["symbol"]
    for key in PARAMETERS:
        setattr(args, key, run[key])
    if run["windows"] is None:
        args.signals = args.replay / "prices.csv"
    else:
        args.csv = args.replay / "prices.csv"
        args.fast, args.slow = run["windows"]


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
            cli.error(
                "Specify a ticker and --start, or use --csv, --signals or --replay."
            )
    args = cli.parse_args(argv)
    if args.replay:
        try:
            _restore(args)
        except (OSError, ValueError, OverflowError) as exc:
            cli.error(str(exc))
    args.fast = 50 if args.fast is None else args.fast
    args.slow = 200 if args.slow is None else args.slow
    source = args.csv or args.signals
    if args.symbol is not None and (not source or not args.symbol.strip()):
        cli.error("--symbol requires a nonempty label and a local CSV input.")
    if not args.signals and not 0 < args.fast < args.slow:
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
        if source:
            symbol = args.symbol.strip() if args.symbol else source.stem
            prices = load_csv(source, signals=args.signals is not None)
        else:
            symbol = args.ticker.strip().upper()
            # Allow for weekends and holidays. The engine counts actual observations.
            warmup = args.start - timedelta(days=2 * args.slow + 14)
            prices = load_market_data(symbol, warmup.isoformat(), args.end.isoformat())
        if args.end:
            prices = prices.loc[prices.index < pd.Timestamp(args.end)]
        settings = {
            k: getattr(args, k) for k in PARAMETERS if getattr(args, k) is not None
        }
        if "cash" in settings:
            settings["initial_cash"] = settings.pop("cash")
        engine = BacktestingEngine(
            prices, symbol=symbol, fast=args.fast, slow=args.slow, **settings
        )
        engine.run_backtest(start=args.start)
        if args.replay and engine.history.index[0].date() != args.start:
            cli.error("Saved start date is inconsistent with the price history.")
        engine.print_portfolio_summary()
        study = TimingStudy(engine)
        study.print_summary()
        if args.output:
            save_report(engine, args.output, source, study=study)
            print(f"Interactive report: {args.output / 'report.html'}")
        if args.plot:
            engine.plot_portfolio_value()
    except (OSError, ValueError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
