"""Console, spreadsheet and chart views of the same daily account history."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from attribution import attribute
from rotations import timing_rotations
from snapshot import write_snapshot


def _format(number, spec):
    return format(number, spec) if pd.notna(number) else "n/a"


def print_report(engine):
    history = engine.history
    print(
        f"{engine.symbol}  |  {engine.strategy}  |  "
        f"{history.index[0]:%Y-%m-%d} to {history.index[-1]:%Y-%m-%d}  |  "
        f"{len(history):,} sessions"
    )
    print(
        f"Starting cash {engine.initial_cash:,.2f}  |  Allocation {engine.allocation:.1%}  |  "
        f"Commission {engine.commission * 10000:g} bps  |  Slippage {engine.slippage * 10000:g} bps"
        f"  |  Risk-free rate {engine.risk_free_rate:.2%}\n"
    )
    print(f"{'':21}{'Strategy':>17}{'Buy & hold':>17}")
    for key, label, spec in [
        ("ending_equity", "Ending equity", ",.2f"),
        ("net_pnl", "Net P&L", "+,.2f"),
        ("total_return", "Total return", ".2%"),
        ("annualized_return", "Annualized return", ".2%"),
        ("volatility", "Annual volatility", ".2%"),
        ("sharpe", "Sharpe ratio", ".2f"),
        ("max_drawdown", "Max drawdown", ".2%"),
        ("time_in_market", "Time invested", ".1%"),
        ("fees", "Fees", ",.2f"),
        ("slippage", "Slippage", ",.2f"),
        ("realized_pnl", "Realized P&L", "+,.2f"),
        ("open_pnl", "Open P&L", "+,.2f"),
    ]:
        left, right = engine.summary.loc[key]
        print(f"{label:21}{_format(left, spec):>17}  {_format(right, spec):>15}")

    stats = engine.summary["Strategy"]
    print(
        f"\nClosed trades {stats['closed_trades']:.0f}  |  Win rate {_format(stats['win_rate'], '.1%')}  |  "
        f"Mean trade {_format(stats['mean_trade_return'], '.2%')}"
    )
    print(
        f"Cash {engine.portfolio['cash']:,.2f}  |  Units {history['shares'].iloc[-1]:,.4f}"
    )


class TimingStudy:
    """Compare the actual schedule with holding and with matched alternatives."""

    def __init__(self, engine):
        self.attribution = attribute(engine)
        self.rotations = timing_rotations(engine)
        returns = self.rotations["total_return"]
        actual = engine.summary.at["total_return", "Strategy"]
        difference = returns - actual
        tolerance = 1e-12 * max(1, abs(1 + actual))
        self.below = int((difference < -tolerance).sum())
        self.ties = int((difference.abs() <= tolerance).sum())
        self.median = float(returns.median()) if len(returns) else None

    def print_summary(self):
        totals = self.attribution.totals
        print(
            f"\nEnding gap vs. holding {totals.sum():+,.2f}  |  Effects at the final close"
        )
        print(
            f"Cash intraday {totals.cash_intraday:+,.2f}  |  Overnight {totals.cash_overnight:+,.2f}"
            f"  |  Idle cash {totals.unallocated:+,.2f}  |  Relative costs {totals.relative_costs:+,.2f}"
        )
        if self.median is not None:
            print(
                f"Strategy beat {self.below:,} of {len(self.rotations):,} matched shifts"
                f" ({self.ties:,} tied)  |  Median return {self.median:.2%}  |  Retrospective comparison"
            )


def _write_html(path, engine, study):
    h = engine.history
    periods = study.attribution.periods.copy()
    for key in ("start", "end"):
        periods[key] = [date.strftime("%Y-%m-%d") for date in periods[key]]
    data = {
        "symbol": engine.symbol,
        "strategy": engine.strategy,
        "start": engine.initial_cash,
        "allocation": engine.allocation,
        "commission": engine.commission_bps,
        "slippage": engine.slippage_bps,
        "dates": h.index.strftime("%Y-%m-%d").tolist(),
        "equity": h["equity"].tolist(),
        "benchmark": h["benchmark"].tolist(),
        "drawdown": h["drawdown"].tolist(),
        "benchmark_drawdown": h["benchmark_drawdown"].tolist(),
        "attribution": study.attribution.totals.to_dict(),
        "below": study.below,
        "ties": study.ties,
        "median": study.median,
        "periods": periods.to_dict("records"),
        "alternatives": study.rotations["total_return"].sort_values().tolist(),
        "invested": int((h["shares"] > 0).sum()),
        "fills": len(engine.trades),
    }
    assets = Path(__file__).parent / "templates"
    template = (assets / "report.html").read_text(encoding="utf-8")
    template = template.replace(
        "__STYLE__", (assets / "report.css").read_text(encoding="utf-8")
    )
    template = template.replace(
        "__SCRIPT__", (assets / "report.js").read_text(encoding="utf-8")
    )
    # Keep user-supplied labels inside the JSON block, even if they contain closing tags.
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    path.write_text(template.replace("__RUN_DATA__", payload), encoding="utf-8")


def save_report(engine, directory: Path, source: Path | None = None, *, study=None):
    study = study or TimingStudy(engine)
    prices = engine.data[["Open", "Close"]].copy()
    if engine.windows is None:
        prices["signal"] = engine.data["signal"].astype(int)

    returns = engine.history[["return", "benchmark_return"]]
    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    tables = {
        "prices.csv": prices,
        "attribution.csv": study.attribution.daily,
        "cash_periods.csv": study.attribution.periods.set_index("start"),
        "rotations.csv": study.rotations.set_index("shift_sessions"),
        "equity.csv": engine.history,
        "trades.csv": engine.fills.set_index("date"),
        "summary.csv": engine.summary.rename_axis("metric"),
        "yearly.csv": yearly.rename_axis("year"),
    }
    files = [*tables, "performance.png", "run.json", "report.html"]
    directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        path = directory / name
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected an output file at {path}.")
        if source and path.exists() and source.samefile(path):
            raise ValueError(
                "Choose an output directory that will not overwrite the input CSV."
            )

    # Finish all calculations and rendering before replacing a previous report.
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        for name, table in tables.items():
            table.to_csv(stage / name)
        write_snapshot(engine, stage)
        plot_portfolio(engine, path=stage / "performance.png")
        _write_html(stage / "report.html", engine, study)
        for name in files:
            (stage / name).replace(directory / name)


def plot_portfolio(engine, *, path=None, show=False):
    """Mark actual fills on closing equity and show losses from each prior peak."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    history = engine.history
    dates = history.index
    ink, muted, green, blue, red = "#16283B", "#51667B", "#007B68", "#5176B2", "#CB5339"
    fig, (value, loss) = plt.subplots(
        2, 1, sharex=True, figsize=(11, 6.6), height_ratios=(2.5, 1)
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.77, bottom=0.10, hspace=0.25)
    fig.text(
        0.10,
        0.915,
        f"{engine.symbol}   /   {engine.strategy}",
        parse_math=False,
        fontsize=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.10,
        0.86,
        f"{dates[0]:%d %b %Y}  –  {dates[-1]:%d %b %Y}    ·    "
        f"Initial cash {engine.initial_cash:,.0f}    ·    Allocation {engine.allocation:.0%}    ·    "
        f"{engine.commission * 10000:g} bps commission    ·    {engine.slippage * 10000:g} bps slippage",
        fontsize=10,
        color=muted,
    )

    for ax in (value, loss):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E8ED", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=muted, labelsize=9)
        ax.margins(x=0.01)
    value.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    loss.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    loss.set_title("Drawdown", loc="left", fontsize=11, color=ink, weight="bold", pad=9)
    marker = "o" if len(dates) == 1 else None
    for name, column, dd, color, order in [
        ("Strategy", "equity", "drawdown", green, 3),
        ("Buy & hold", "benchmark", "benchmark_drawdown", blue, 2),
    ]:
        total = engine.summary.at["total_return", name]
        value.plot(
            dates,
            history[column],
            color=color,
            linewidth=1.6,
            marker=marker,
            zorder=order,
            label=f"{name}  {total:+.1%}",
        )
        loss.plot(
            dates, history[dd], color=color, linewidth=1.1, zorder=order, marker=marker
        )
        loss.fill_between(dates, history[dd], 0, color=color, alpha=0.09)

    loss.set_ylim(top=0 if len(dates) > 1 else 0.002)
    fills = engine.fills
    for side, marker, color in [("BUY", "^", green), ("SELL", "v", red)]:
        days = fills.loc[fills["side"] == side, "date"]
        if len(days):
            value.scatter(
                days,
                history.loc[days, "equity"],
                marker=marker,
                s=62,
                color=color,
                edgecolors="white",
                linewidth=0.9,
                zorder=4,
                label=side.title(),
            )

    value.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        borderaxespad=0,
        frameon=False,
        ncol=4,
        labelcolor=ink,
        fontsize=10,
    )
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    if len(dates) <= 7:
        loss.set_xticks(dates, labels=dates.strftime("%Y-%m-%d"))
        if len(dates) == 1:
            value.set_xlim(
                dates[0] - pd.Timedelta(days=1), dates[0] + pd.Timedelta(days=1)
            )
    else:
        loss.xaxis.set_major_locator(locator)
        loss.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    try:
        if path:
            fig.savefig(path, dpi=160)
        if show:
            plt.show()
    finally:
        plt.close(fig)
