import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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

    def run_cli(self, *args):
        command = [sys.executable, SCRIPT, "--csv", self.csv, "--output", self.output]
        settings = ["--fast", "1", "--slow", "2", "--cash", "1000"]
        return subprocess.run(
            [*command, *settings, *args],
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
