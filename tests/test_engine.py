import unittest
from math import sqrt
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtesting import BacktestingEngine, load_market_data


def prices(opens, closes, signals=None):
    dates = pd.bdate_range("2020-01-01", periods=len(opens))
    data = pd.DataFrame({"Open": opens, "Close": closes}, index=dates)
    if signals is not None:
        data["signal"] = signals
    return data


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.data = prices([9, 12, 20, 30, 15, 60], [10, 15, 25, 20, 30, 50])
        self.engine = BacktestingEngine(self.data, fast=1, slow=2, initial_cash=1000)

    def test_next_open_fills_and_daily_marks(self):
        history = self.engine.run_backtest()
        fills = self.engine.fills
        self.assertEqual(fills["date"].tolist(), self.data.index[[2, 4, 5]].tolist())
        np.testing.assert_allclose(fills["quantity"], [50, -50, 12.5])
        np.testing.assert_allclose(history["equity"], [1250, 1000, 750, 625])
        np.testing.assert_allclose(history["benchmark"], [1250, 1000, 1500, 2500])
        np.testing.assert_allclose(history["drawdown"], [0, -0.2, -0.4, -0.5])
        self.assertEqual(self.engine.calculate_performance(), (-375, -0.25, 0))
        self.assertEqual(self.engine.summary.at["realized_pnl", "Strategy"], -250)
        self.assertEqual(self.engine.summary.at["open_pnl", "Strategy"], -125)

    def test_future_prices_cannot_change_past_balances(self):
        shorter = BacktestingEngine(
            self.data.iloc[:-1], initial_cash=1000, fast=1, slow=2
        )
        pd.testing.assert_frame_equal(
            shorter.run_backtest(), self.engine.run_backtest().iloc[:-1]
        )
        self.assertEqual(shorter.portfolio, {"cash": 750, "positions": {}})

    def test_repeated_runs_start_from_cash_and_leave_inputs_intact(self):
        original = self.data.copy()
        first = self.engine.run_backtest().copy()
        pd.testing.assert_frame_equal(self.engine.run_backtest(), first)
        pd.testing.assert_frame_equal(self.data, original)
        self.assertEqual(len(self.engine.trades), 3)

    def test_fees_slippage_and_net_trade_return(self):
        data = prices([1, 100, 120], [1, 100, 120], [1, -1, 1])
        engine = BacktestingEngine(
            data, initial_cash=1020.10, commission_bps=100, slippage_bps=100
        )
        history = engine.run_backtest()
        np.testing.assert_allclose(engine.fills["quantity"], [10, -10])
        np.testing.assert_allclose(engine.fills["fee"], [10.10, 11.88])
        np.testing.assert_allclose(engine.fills["slippage"], [10, 12])
        np.testing.assert_allclose(history["cash"], [0, 1176.12])
        np.testing.assert_allclose(history["benchmark"], [1000, 1200])
        np.testing.assert_allclose(
            engine.calculate_performance(), [156.02, 156.02 / 1020.10, 1]
        )

    def test_partial_entry_stays_in_place_until_exit(self):
        data = prices([10, 10, 12, 15], [10, 11, 13, 12], [1, 1, 0, 1])
        engine = BacktestingEngine(data, initial_cash=1000, allocation=0.25)
        history = engine.run_backtest()
        np.testing.assert_allclose(history["cash"], [750, 750, 1125])
        np.testing.assert_allclose(history["shares"], [25, 25, 0])
        self.assertEqual(engine.calculate_performance(), (125, 0.5, 1))

    def test_flat_round_trip_is_not_a_win(self):
        engine = BacktestingEngine(prices([7] * 3, [7] * 3, [1, 0, 1]))
        engine.run_backtest()
        self.assertEqual(engine.calculate_performance(), (0, 0, 0))

    def test_numpy_parameters_do_not_reduce_accounting_precision(self):
        data = prices([7.23] * 3, [7.23] * 3, [1, 0, 1])
        engine = BacktestingEngine(
            data,
            allocation=np.float32(0.25),
            commission_bps=np.float32(0),
            slippage_bps=np.float32(0),
        )
        engine.run_backtest()
        self.assertEqual(engine.calculate_performance(), (0, 0, 0))
        self.assertEqual(engine.summary.at["realized_pnl", "Strategy"], 0)

    def test_equal_averages_do_not_trigger_a_rounding_trade(self):
        # The two- and three-session averages both equal 9.76 at the third close.
        data = prices([10] * 4, [9.76, 9.64, 9.88, 11])
        engine = BacktestingEngine(data, fast=2, slow=3)
        engine.run_backtest()
        self.assertTrue(engine.fills.empty)
        self.assertEqual(engine.summary.at["total_return", "Strategy"], 0)

    def test_start_uses_local_session_date(self):
        data = self.data.tz_localize("America/New_York").assign(name="sample")
        start = data.index[3] + pd.Timedelta(hours=20)
        engine = BacktestingEngine(data, fast=1, slow=2)
        history = engine.run_backtest(start=start)
        self.assertEqual(history.index[0], self.data.index[3])
        self.assertEqual(engine.symbol, "Asset")
        with self.assertRaises(ValueError):
            engine.run_backtest(start=pd.NaT)

    def test_no_cross_and_last_close_do_not_create_a_trade(self):
        engine = BacktestingEngine(prices([8] * 4, [8, 8, 8, 9]), fast=1, slow=2)
        engine.run_backtest()
        self.assertTrue(engine.fills.empty)
        np.testing.assert_array_equal(engine.get_portfolio_returns(), [0, 0])
        np.testing.assert_allclose(engine.calculate_performance(), [0, np.nan, np.nan])
        self.assertTrue(np.isnan(engine.summary.at["sharpe", "Strategy"]))

    def test_one_session_includes_opening_loss(self):
        engine = BacktestingEngine(
            prices([50, 100], [50, 80], [1, 0]), initial_cash=100
        )
        engine.run_backtest()
        self.assertEqual(engine.get_portfolio_value(80), 80)
        self.assertAlmostEqual(engine.summary.at["max_drawdown", "Strategy"], -0.2)
        self.assertTrue(np.isnan(engine.summary.at["volatility", "Strategy"]))
        self.assertTrue(np.isnan(engine.calculate_performance()[2]))

    def test_annualization_and_daily_excess_returns(self):
        # 126 pairs of +10% and -10%, with 252 sessions in the measured window.
        closes = np.r_[100, 100 * np.cumprod([1.1, 0.9] * 126)]
        engine = BacktestingEngine(
            prices([100] * 253, closes, [1] * 253), risk_free_rate=0.04
        )
        engine.run_backtest()
        stats = engine.summary["Strategy"]
        daily_std = 0.1 * sqrt(252 / 251)
        self.assertAlmostEqual(stats["annualized_return"], 0.99**126 - 1)
        self.assertAlmostEqual(stats["volatility"], daily_std * sqrt(252))
        self.assertAlmostEqual(
            stats["sharpe"], (1 - 1.04 ** (1 / 252)) / daily_std * sqrt(252)
        )

    def test_invalid_parameters_and_insufficient_warmup(self):
        for kwargs in [
            {"fast": 2, "slow": 2},
            {"initial_cash": np.nan},
            {"allocation": 1.1},
            {"commission_bps": -1},
            {"slippage_bps": 10000},
            {"risk_free_rate": -1},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BacktestingEngine(self.data, **kwargs)
        with self.assertRaisesRegex(ValueError, "No tradable sessions"):
            BacktestingEngine(self.data).run_backtest()

    def test_invalid_prices_dates_and_signals(self):
        for data in [
            self.data.iloc[::-1],
            self.data.iloc[[0, 0]],
            self.data.drop(columns="Open"),
            self.data.assign(Open=np.inf),
            self.data.assign(Close=np.nan),
            self.data.assign(Open=True),
            self.data.assign(Close=[10, 12, 13, 14, 15, True]),
            self.data.assign(Open=self.data.index),
            self.data.assign(Close=1 + 2j),
            self.data.assign(signal=2),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                BacktestingEngine(data)

    def test_extreme_prices_cannot_produce_infinite_results(self):
        for opening, close in [(1e-310, 1), (1, 1e305), (1, 1e200)]:
            data = prices([1, opening, 1], [1, close, 1], [1, 1, 1])
            with (
                self.subTest(opening=opening, close=close),
                self.assertRaisesRegex(ValueError, "out of range"),
            ):
                BacktestingEngine(data).run_backtest()


class DownloadTests(unittest.TestCase):
    @patch("yfinance.download")
    def test_single_ticker_columns(self, download):
        single = prices([1, 2, 3], [2, 3, 4])
        for data in (single, pd.concat({"SPY": single}, axis=1).swaplevel(axis=1)):
            download.return_value = data
            result = load_market_data("spy", "2020-01-01", "2020-01-04")
            self.assertTrue(download.call_args.kwargs["auto_adjust"])
            self.assertEqual(list(result.columns), ["Open", "Close"])
            self.assertEqual(BacktestingEngine(result).symbol, "SPY")

    @patch("yfinance.download")
    def test_empty_download(self, download):
        download.return_value = pd.DataFrame()
        with self.assertRaisesRegex(ValueError, "No prices for SPY"):
            load_market_data("SPY", "2020-01-01", "2020-01-04")
