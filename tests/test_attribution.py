import unittest

import numpy as np

from attribution import attribute
from engine import BacktestingEngine
from tests.test_engine import prices


class AttributionTests(unittest.TestCase):
    def test_reentry_gap_and_final_cash_period(self):
        data = prices([100, 100, 100, 80, 80], [100, 100, 50, 100, 40], [1, 0, 1, 0, 0])
        engine = BacktestingEngine(data, initial_cash=1_000)
        engine.run_backtest()
        result = attribute(engine)

        # Sitting out 100 to 50 gains ten shares, then the gap to 80 costs 7.5.
        # The final close values both effects at 40 per share.
        periods = result.periods
        self.assertEqual(periods["start"].tolist(), data.index[[2, 4]].tolist())
        self.assertEqual(periods["end"].tolist(), data.index[[3, 4]].tolist())
        self.assertEqual(periods["end_price"].tolist(), ["open", "close"])
        np.testing.assert_allclose(periods["asset_return"], [-0.2, -0.5])
        np.testing.assert_allclose(periods["intraday"], [400, 500])
        np.testing.assert_allclose(periods["overnight"], [-300, 0])
        np.testing.assert_allclose(periods["impact"], [100, 500])
        self.assertAlmostEqual(result.totals.sum(), 600)

    def test_partial_entry_separates_idle_cash_from_cost_savings(self):
        data = prices([100, 100, 200], [100, 150, 200], [1, 1, 1])
        engine = BacktestingEngine(
            data,
            initial_cash=2040.20,
            allocation=0.5,
            commission_bps=100,
            slippage_bps=100,
        )
        engine.run_backtest()
        result = attribute(engine)
        self.assertTrue(result.periods.empty)
        # The strategy buys 10 shares against 20 for buy & hold. The 20.10
        # saved on entry would have doubled by the last close.
        self.assertAlmostEqual(result.totals["relative_costs"], 40.20)
        self.assertAlmostEqual(result.totals["unallocated"], -1020.10)
        self.assertAlmostEqual(result.totals.sum(), -979.90)

    def test_no_strategy_fills_still_credits_avoided_benchmark_fee(self):
        data = prices([100, 100], [100, 120], [0, 0])
        engine = BacktestingEngine(data, initial_cash=1010, commission_bps=100)
        engine.run_backtest()
        totals = attribute(engine).totals
        self.assertAlmostEqual(totals["relative_costs"], 12)
        self.assertAlmostEqual(totals["cash_intraday"], -202)
        self.assertAlmostEqual(totals.sum(), -190)

    def test_running_effects_reconcile_to_each_pretrade_balance(self):
        rng = np.random.default_rng(241)
        for n in (2, 3, 18, 63, 252):
            opens, closes = rng.uniform(90, 110, (2, n))
            data = prices(opens, closes, rng.integers(2, size=n))
            engine = BacktestingEngine(
                data, allocation=0.4 if n % 2 else 1, commission_bps=2, slippage_bps=7
            )
            history = engine.run_backtest()
            result = attribute(engine)
            last = closes[-1]
            marks = np.r_[opens[2:], last]
            value = history["cash"] + history["shares"] * marks
            expected = value * last / marks - history["benchmark"].iloc[-1]
            np.testing.assert_allclose(
                result.daily.sum(axis=1).cumsum(), expected, rtol=1e-11, atol=1e-8
            )
            self.assertEqual(
                result.periods["sessions"].sum(), (history["shares"] == 0).sum()
            )
