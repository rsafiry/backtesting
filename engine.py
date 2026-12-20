"""Daily, single-asset backtests with close signals and next-open execution."""

from math import isclose, isfinite, sqrt

import numpy as np
import pandas as pd

SESSIONS = 252
TRADE_COLUMNS = [
    "date",
    "symbol",
    "side",
    "quantity",
    "price",
    "fee",
    "slippage",
    "pnl",
    "return",
]


def validate_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Require one complete, chronologically ordered bar per trading date."""
    if data.empty:
        raise ValueError("No prices in the requested range.")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Prices require a DatetimeIndex.")
    data = data.copy()
    dates = data.index.tz_localize(None).normalize()
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and in ascending order.")
    data.index = dates.rename("Date")
    if not data.columns.is_unique or not {"Open", "Close"}.issubset(data.columns):
        raise ValueError("Expected one Open and one Close column.")
    for column in ("Open", "Close"):
        values = data[column]
        if values.dtype.kind not in "iuf":
            # Parse numeric strings without turning booleans or dates into prices.
            values = pd.to_numeric(values.astype("string"), errors="coerce")
        values = values.astype(float)
        invalid = ~np.isfinite(values) | (values <= 0)
        if invalid.any():
            raise ValueError(f"Invalid {column} price on {dates[invalid][0].date()}.")
        data[column] = values
    return data


def sma_signal(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """Return the desired position at each close. Missing values denote warm-up."""
    if not 0 < fast < slow:
        raise ValueError("Windows must satisfy 0 < fast < slow.")
    short_ma = close.rolling(fast).mean()
    long_ma = close.rolling(slow).mean()
    # Different window lengths can round equal averages a few ulps apart.
    tied = np.isclose(short_ma, long_ma, rtol=1e-14, atol=0)
    return ((short_ma > long_ma) & ~tied).astype(float).where(long_ma.notna())


def _statistics(equity: pd.Series, initial_cash: float, risk_free: float):
    if not np.isfinite(equity).all() or (equity <= 0).any():
        raise ValueError("Portfolio value out of range. Check prices and initial cash.")
    # The first return includes the move from the opening balance to the first close.
    returns = equity / equity.shift(fill_value=initial_cash) - 1
    drawdown = equity / equity.cummax().clip(lower=initial_cash) - 1
    growth = float(equity.iloc[-1]) / initial_cash
    if not isfinite(growth) or not np.isfinite(returns).all():
        raise ValueError("Portfolio return out of range. Check prices.")
    daily_rate = (1 + risk_free) ** (1 / SESSIONS) - 1
    std = returns.std(ddof=1) if len(returns) > 1 else np.nan
    sharpe = (
        (returns.mean() - daily_rate) / std * sqrt(SESSIONS) if std > 1e-12 else np.nan
    )
    metrics = {
        "ending_equity": equity.iloc[-1],
        "net_pnl": equity.iloc[-1] - initial_cash,
        "total_return": growth - 1,
        "annualized_return": (
            growth ** (SESSIONS / len(returns)) - 1
            if len(returns) >= SESSIONS
            else np.nan
        ),
        "volatility": std * sqrt(SESSIONS),
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
    }
    return returns, drawdown, metrics


class BacktestingEngine:
    """Trade one long position or hold cash. An optional signal column overrides SMA."""

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        symbol: str | None = None,
        initial_cash: float = 1_000_000,
        fast: int = 50,
        slow: int = 200,
        allocation: float = 1.0,
        commission_bps: float = 0,
        slippage_bps: float = 0,
        risk_free_rate: float = 0,
    ):
        if not isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("Initial cash must be positive and finite.")
        if not 0 < allocation <= 1:
            raise ValueError("Allocation must be greater than 0 and at most 1.")
        if not (0 <= commission_bps < 10_000 and 0 <= slippage_bps < 10_000):
            raise ValueError("Commission and slippage must each be in [0, 10000) bps.")
        if not isfinite(risk_free_rate) or risk_free_rate <= -1:
            raise ValueError(
                "Annual risk-free rate must be finite and greater than -1."
            )

        self.data = validate_prices(data)
        self.symbol = (
            symbol or data.attrs.get("symbol") or vars(data).get("name") or "Asset"
        )
        self.initial_cash = float(initial_cash)
        self.allocation = float(allocation)
        self.commission_bps = float(commission_bps)
        self.slippage_bps = float(slippage_bps)
        self.commission = self.commission_bps / 10_000
        self.slippage = self.slippage_bps / 10_000
        self.risk_free_rate = float(risk_free_rate)
        if "signal" in self.data:
            if not self.data["signal"].isin([-1, 0, 1]).all():
                raise ValueError("Signals must be 1 (long), 0 or -1 (cash).")
            self.windows = None
            self.strategy = "Custom signal"
        else:
            self.data["signal"] = sma_signal(self.data["Close"], fast, slow)
            self.windows = (int(fast), int(slow))
            self.strategy = f"SMA {fast}/{slow}"

        self.portfolio = {"cash": self.initial_cash, "positions": {}}
        self.trades = []
        self.history = pd.DataFrame()
        self.summary = pd.DataFrame()

    def _buy(self, budget: float, opening: float):
        price = opening * (1 + self.slippage)
        notional = budget / (1 + self.commission)
        shares = notional / price
        if not isfinite(shares) or shares <= 0:
            raise ValueError(
                "Position size out of range. Check prices and initial cash."
            )
        return shares, price, notional * self.commission

    def run_backtest(self, start=None) -> pd.DataFrame:
        """Run from cash. Earlier observations may inform the first opening trade."""
        bars = self.data[["Open", "Close"]].copy()
        bars["target"] = self.data["signal"].shift()
        if start is not None:
            day = pd.Timestamp(start)
            if pd.isna(day):
                raise ValueError("Expected a valid start date.")
            bars = bars.loc[day.tz_localize(None).normalize() :]
        bars = bars.dropna(subset=["target"])
        if bars.empty:
            raise ValueError(
                "No tradable sessions. Supply more history or use shorter windows."
            )

        try:
            with np.errstate(over="raise", invalid="raise"):
                self._simulate(bars)
                self.history = bars
                self.summary = self._summarize(bars)
        except FloatingPointError as exc:
            raise ValueError(
                "Backtest out of range. Check prices and initial cash."
            ) from exc
        return bars

    def _simulate(self, bars: pd.DataFrame) -> None:
        cash = self.initial_cash
        shares = cost = 0.0
        trades, balances = [], []
        for date, opening, close, target in bars.itertuples(name=None):
            want_long = target == 1
            if want_long != (shares > 0):
                pnl = trade_return = None
                if want_long:
                    cost = cash * self.allocation
                    shares, price, fee = self._buy(cost, opening)
                    cash -= cost
                    quantity = shares
                else:
                    price = opening * (1 - self.slippage)
                    fee = shares * price * self.commission
                    proceeds = shares * price - fee
                    # Fractional shares can introduce a spurious win on a flat trade.
                    if isclose(proceeds, cost, rel_tol=1e-12):
                        proceeds = cost
                    cash += proceeds
                    pnl = proceeds - cost
                    trade_return = pnl / cost
                    quantity = -shares
                    shares = 0.0
                trades.append(
                    {
                        "date": date,
                        "symbol": self.symbol,
                        "side": "BUY" if want_long else "SELL",
                        "quantity": quantity,
                        "price": price,
                        "fee": fee,
                        "slippage": abs(quantity * (opening - price)),
                        "pnl": pnl,
                        "return": trade_return,
                    }
                )
            balances.append((cash, shares, cash + shares * close))

        bars[["cash", "shares", "equity"]] = balances
        self.portfolio = {
            "cash": cash,
            "positions": {self.symbol: shares} if shares else {},
        }
        self.trades = trades

    def _summarize(self, bars: pd.DataFrame) -> pd.DataFrame:
        first_open = bars["Open"].iloc[0]
        units, entry, hold_fee = self._buy(self.initial_cash, first_open)
        bars["benchmark"] = units * bars["Close"]
        metrics = {}
        for name, column, prefix in [
            ("Strategy", "equity", ""),
            ("Buy & hold", "benchmark", "benchmark_"),
        ]:
            bars[prefix + "return"], bars[prefix + "drawdown"], metrics[name] = (
                _statistics(bars[column], self.initial_cash, self.risk_free_rate)
            )

        fills = self.fills
        realized = fills["pnl"].sum()
        pnl, mean_return, win_rate = self.calculate_performance()
        metrics["Strategy"].update(
            realized_pnl=realized,
            open_pnl=pnl - realized if self.portfolio["positions"] else 0,
            fees=fills["fee"].sum(),
            slippage=fills["slippage"].sum(),
            time_in_market=(bars["shares"] > 0).mean(),
            closed_trades=(fills["side"] == "SELL").sum(),
            mean_trade_return=mean_return,
            win_rate=win_rate,
        )
        metrics["Buy & hold"].update(
            realized_pnl=0,
            open_pnl=metrics["Buy & hold"]["net_pnl"],
            fees=hold_fee,
            slippage=units * (entry - first_open),
            time_in_market=1,
            closed_trades=0,
        )
        return pd.DataFrame(metrics)

    @property
    def fills(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades, columns=TRADE_COLUMNS)

    def calculate_performance(self) -> tuple[float, float, float]:
        """Return marked P&L, mean closed trade return and fraction of profitable exits."""
        if self.history.empty:
            raise RuntimeError("Run the backtest first.")
        pnl = self.history["equity"].iloc[-1] - self.initial_cash
        closed = [t["return"] for t in self.trades if t["side"] == "SELL"]
        if not closed:
            return pnl, np.nan, np.nan
        return pnl, float(np.mean(closed)), sum(r > 0 for r in closed) / len(closed)

    def get_portfolio_value(self, price: float) -> float:
        return (
            self.portfolio["cash"]
            + self.portfolio["positions"].get(self.symbol, 0) * price
        )

    def get_portfolio_returns(self) -> np.ndarray:
        if self.history.empty:
            raise RuntimeError("Run the backtest first.")
        return self.history["return"].to_numpy(copy=True)

    def print_portfolio_summary(self):
        from report import print_report

        print_report(self)

    def plot_portfolio_value(self):
        from report import plot_portfolio

        return plot_portfolio(self, show=True)
