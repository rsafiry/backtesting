import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtesting import load_csv, load_market_data

SCRIPT = Path(__file__).resolve().parents[1] / "backtesting.py"
PRICES = """Date,Open,Close
2025-01-06,9,10
2025-01-07,12,15
2025-01-08,20,25
2025-01-09,30,20
2025-01-10,15,30
2025-01-13,60,50
"""


class CsvCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.csv = self.root / "fixture.csv"
        self.csv.write_text(PRICES, encoding="utf-8")
        self.output = self.root / "results"

    def run_cli(self, *args, source="--csv"):
        settings = [source, self.csv, "--output", self.output, "--cash", "1000"]
        if source == "--csv":
            settings.extend(["--fast", "1", "--slow", "2"])
        return self.invoke(*settings, *args)

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, SCRIPT, *args],
            check=False,
            cwd=self.root,
            env={**os.environ, "MPLBACKEND": "Agg"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_offline_report(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("buy & hold", result.stdout.lower())

        equity = pd.read_csv(self.output / "equity.csv")
        np.testing.assert_allclose(equity["equity"], [1250, 1000, 750, 625])
        self.assertAlmostEqual(equity["benchmark"].iloc[-1], 2500)
        trades = pd.read_csv(self.output / "trades.csv")
        self.assertEqual(trades["side"].tolist(), ["BUY", "SELL", "BUY"])
        np.testing.assert_allclose(trades["price"], [20, 15, 60])
        summary = pd.read_csv(self.output / "summary.csv", index_col="metric")
        yearly = pd.read_csv(self.output / "yearly.csv", index_col="year")
        self.assertAlmostEqual(
            yearly.at[2025, "return"], summary.at["total_return", "Strategy"]
        )
        self.assertTrue(
            (self.output / "performance.png").read_bytes().startswith(b"\x89PNG")
        )
        prices = pd.read_csv(self.output / "prices.csv")
        pd.testing.assert_frame_equal(
            prices[["Date", "Open", "Close"]], pd.read_csv(self.csv), check_dtype=False
        )

    def test_date_range_uses_prior_closes_without_carrying_positions(self):
        result = self.run_cli("--start", "2025-01-09", "--end", "2025-01-13")
        self.assertEqual(result.returncode, 0, result.stderr)
        equity = pd.read_csv(self.output / "equity.csv")
        self.assertEqual(equity["Date"].tolist(), ["2025-01-09", "2025-01-10"])
        np.testing.assert_allclose(equity["equity"], [1000 * 20 / 30, 500], rtol=1e-5)

    def test_custom_signals_are_opt_in_and_fill_next_open(self):
        prices = pd.read_csv(self.csv)
        prices["signal"] = [1, -1, 0, 0, 0, 1]
        prices.to_csv(self.csv, index=False)
        self.assertNotIn("signal", load_csv(self.csv))
        result = self.run_cli("--symbol", "SPY", source="--signals")
        self.assertEqual(result.returncode, 0, result.stderr)
        trades = pd.read_csv(self.output / "trades.csv")
        self.assertEqual(trades["symbol"].tolist(), ["SPY", "SPY"])
        self.assertEqual(trades["side"].tolist(), ["BUY", "SELL"])
        np.testing.assert_allclose(trades["price"], [12, 20])
        self.assert_replay()

    def assert_replay(self):
        copy = self.root / "copy"
        result = self.invoke("--replay", self.output, "--output", copy)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in [
            "run.json",
            "equity.csv",
            "trades.csv",
            "summary.csv",
            "report.html",
            "rotations.csv",
            "attribution.csv",
            "cash_periods.csv",
        ]:
            self.assertEqual(
                (self.output / name).read_bytes(), (copy / name).read_bytes(), name
            )

    def test_replay_uses_saved_settings_and_rejects_changes(self):
        result = self.run_cli(
            "--start",
            "2025-01-09",
            "--symbol",
            "SPY",
            "--allocation",
            ".37",
            "--commission-bps",
            "3.1",
            "--slippage-bps",
            "2.3",
            "--risk-free-rate",
            ".04",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_replay()
        conflict = self.invoke("--replay", self.output, "--cash", "2000")
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("--replay accepts only", conflict.stderr)
        manifest = self.output / "run.json"
        original = manifest.read_text(encoding="utf-8")
        manifest.write_text(
            json.dumps({**json.loads(original), "output": "unexpected"}),
            encoding="utf-8",
        )
        rejected = self.invoke("--replay", self.output)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("run.json", rejected.stderr)
        manifest.write_text(original, encoding="utf-8")
        (self.output / "prices.csv").write_text(
            PRICES.replace(",20,25", ",21,25"), encoding="utf-8"
        )
        mismatch = self.invoke("--replay", self.output)
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn("SHA-256", mismatch.stderr)

    def test_malformed_csv_rows_and_missing_signals(self):
        with self.assertRaisesRegex(ValueError, "signal column"):
            load_csv(self.csv, signals=True)
        for row in ["2025-01-08,1,200,1300", "2025-01-08,20", "2025-1-8,20,25"]:
            self.csv.write_text(
                PRICES.replace("2025-01-08,20,25", row), encoding="utf-8"
            )
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "line 4"):
                load_csv(self.csv)

    @patch("yfinance.download")
    def test_download_preserves_exchange_dates(self, download):
        prices = load_csv(self.csv)
        download.return_value = prices.tz_localize("Asia/Tokyo")
        result = load_market_data("TEST", "2025-01-06", "2025-01-14")
        self.assertTrue(result.index.equals(prices.index))

    def test_report_cannot_overwrite_its_source(self):
        self.output.mkdir()
        self.csv = self.output / "prices.csv"
        self.csv.write_text(PRICES, encoding="utf-8")
        result = self.run_cli("--end", "2025-01-13")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.csv.read_text(encoding="utf-8"), PRICES)

    def test_invalid_inputs_fail_cleanly(self):
        cases = [
            (PRICES, ["--start", "2025-02-30"]),
            (PRICES, ["--start", "2025-01-10", "--end", "2025-01-09"]),
            (PRICES.replace(",20,25", ",0,25"), []),
        ]
        for prices, args in cases:
            with self.subTest(args=args):
                self.csv.write_text(prices, encoding="utf-8")
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse((self.output / "equity.csv").exists())
