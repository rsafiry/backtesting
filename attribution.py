"""Explain the ending balance gap in units of the asset at the final close."""

from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Attribution:
    daily: pd.DataFrame
    periods: pd.DataFrame

    @property
    def totals(self) -> pd.Series:
        return self.daily.sum()


def attribute(engine) -> Attribution:
    """Split strategy minus hold into time in cash, sizing and execution costs.

    At price P, cash C is worth C/P shares. Over a move from A to B, the
    account's equivalent shares change by C*(1/B - 1/A). Actual shares cancel.
    Multiply by the last close to put every change on the same monetary basis.
    """
    h = engine.history
    if h.empty:
        raise RuntimeError("Run the backtest first.")
    opening, close = h["Open"], h["Close"]
    last = close.iloc[-1]
    next_open = opening.shift(-1, fill_value=last)
    flat = h["shares"].eq(0)
    daytime = h["cash"] * (last / close - last / opening)
    overnight = h["cash"] * (last / next_open - last / close)

    # Value execution losses at the quoted open, before slippage.
    # The benchmark also pays for its initial purchase.
    fills = engine.fills.set_index("date")
    costs = pd.Series(0.0, index=h.index)
    if not fills.empty:
        costs.loc[fills.index] = (
            -(fills["fee"] + fills["slippage"]) * last / opening.loc[fills.index]
        )
    hold = engine.summary["Buy & hold"]
    costs.iloc[0] += (hold["fees"] + hold["slippage"]) * last / opening.iloc[0]
    daily = pd.DataFrame(
        {
            "cash_intraday": daytime.where(flat, 0.0),
            "cash_overnight": overnight.where(flat, 0.0),
            "unallocated": (daytime + overnight).where(~flat, 0.0),
            "relative_costs": costs,
        }
    )

    # The overnight move into a re-entry belongs to the preceding cash period.
    bounds = np.flatnonzero(np.diff(np.r_[False, flat.to_numpy(), False]))
    rows = []
    for start, stop in bounds.reshape(-1, 2):
        end = min(stop, len(h) - 1)
        day = fsum(daytime.iloc[start:stop])
        night = fsum(overnight.iloc[start:stop])
        rows.append(
            (
                h.index[start],
                h.index[end],
                "open" if stop < len(h) else "close",
                stop - start,
                next_open.iloc[stop - 1] / opening.iloc[start] - 1,
                day,
                night,
                day + night,
            )
        )
    periods = pd.DataFrame(
        rows,
        columns=[
            "start",
            "end",
            "end_price",
            "sessions",
            "asset_return",
            "intraday",
            "overnight",
            "impact",
        ],
    )
    return Attribution(daily, periods)
