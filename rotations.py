"""Compare an executed schedule with other placements on the same price path."""

import numpy as np
import pandas as pd

from engine import BacktestingEngine


def timing_rotations(engine: BacktestingEngine) -> pd.DataFrame:
    """Shift the long/cash decisions forward, wrapping at the end of the sample.

    Matching both endpoints keeps the same order counts and terminal exposure.
    These are retrospective comparisons, not signals available at the time.
    """
    history = engine.history
    if history.empty:
        raise RuntimeError("Run the backtest first.")
    active = history["shares"].to_numpy() > 0

    # The first repeat in the doubled sequence is its shortest period.
    pattern = active.tobytes()
    period = (pattern * 2).find(pattern, 1)
    shifts = np.arange(1, period)
    shifts = shifts[
        (active[-shifts] == active[0]) & (active[-shifts - 1] == active[-1])
    ]

    opens = history["Open"].to_numpy()
    buy = opens * (1 + engine.slippage) * (1 + engine.commission)
    sell = opens * (1 - engine.slippage) * (1 - engine.commission)
    # A long final interval is marked at the close without an exit order.
    sell = np.append(sell, history["Close"].iloc[-1])

    # Rotate just the transition dates. Within each long interval shares stay fixed.
    changes = np.flatnonzero(active != np.roll(active, 1))
    long_intervals = slice(0 if active[0] else 1, None, 2)
    growth = np.empty(len(shifts))
    for i, shift in enumerate(shifts):
        turns = np.sort((changes + shift) % len(active))
        bounds = np.concatenate(([0], turns[turns != 0], [len(active)]))
        entries = bounds[:-1][long_intervals]
        exits = bounds[1:][long_intervals]
        factors = sell[exits] / buy[entries]
        growth[i] = np.prod((1 - engine.allocation) + engine.allocation * factors)

    return pd.DataFrame(
        {
            "shift_sessions": shifts,
            "ending_equity": engine.initial_cash * growth,
            "total_return": growth - 1,
        }
    )
