import unittest

import numpy as np
import pandas as pd

from engine import BacktestingEngine
from rotations import timing_rotations


def simulate(schedule, opens, closes, **settings):
    # The extra close supplies the first tradable session's signal.
    data = pd.DataFrame(
        {
            "Open": np.r_[1, opens],
            "Close": np.r_[1, closes],
            "signal": np.r_[schedule, 0],
        },
        index=pd.bdate_range("2020-01-01", periods=len(schedule) + 1),
    )
    engine = BacktestingEngine(data, initial_cash=1_000, **settings)
    engine.run_backtest()
    return engine


class RotationTests(unittest.TestCase):
    def test_only_unique_alternatives_and_no_synthetic_exit(self):
        actual = simulate([1, 0, 1, 1], [100, 110, 120, 200], [110, 120, 200, 250])
        result = timing_rotations(actual)
        # Shift 1 holds from 100 to 120, then from 200 to the final close of 250.
        self.assertEqual(result["shift_sessions"].tolist(), [1])
        self.assertAlmostEqual(result.at[0, "ending_equity"], 1500)
        self.assertAlmostEqual(result.at[0, "total_return"], 0.5)

    def test_repeating_schedule_does_not_overweight_duplicates(self):
        actual = simulate([1, 1, 0, 0, 1] * 3, [10] * 15, [10] * 15)
        self.assertEqual(timing_rotations(actual)["shift_sessions"].tolist(), [4])

    def test_no_alternative(self):
        for schedule in [[0], [1] * 8, [0] * 5, [1, 0, 1, 0]]:
            prices = [10] * len(schedule)
            self.assertTrue(timing_rotations(simulate(schedule, prices, prices)).empty)

    def test_matches_full_replays(self):
        rng = np.random.default_rng(527)
        for n in range(5, 24):
            schedule = rng.integers(2, size=n)
            opens, closes = rng.uniform(80, 120, (2, n))
            settings = {
                "allocation": 0.35 if n % 2 else 1,
                "commission_bps": 9,
                "slippage_bps": 12,
            }
            engine = simulate(schedule, opens, closes, **settings)
            before = engine.history.copy()
            shifts = timing_rotations(engine).set_index("shift_sessions")
            expected = {}
            seen = {tuple(schedule)}
            for offset in range(1, n):
                shifted = np.roll(schedule, offset)
                if (
                    shifted[0] != schedule[0]
                    or shifted[-1] != schedule[-1]
                    or tuple(shifted) in seen
                ):
                    continue
                seen.add(tuple(shifted))
                replay = simulate(shifted, opens, closes, **settings)
                self.assertEqual(len(replay.trades), len(engine.trades))
                expected[offset] = replay.history["equity"].iloc[-1]
            self.assertEqual(shifts.index.tolist(), list(expected))
            np.testing.assert_allclose(
                shifts["ending_equity"], list(expected.values()), rtol=1e-12
            )
            pd.testing.assert_frame_equal(engine.history, before)
