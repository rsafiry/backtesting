import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine import BacktestingEngine
from report import TimingStudy, save_report
from tests.test_engine import prices


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.engine = BacktestingEngine(
            prices([10] * 6, [10] * 6, [1, 1, 0, 1, 1, 0]),
            symbol="A&B </script> label",
        )
        self.engine.run_backtest()

    def test_interactive_report_handles_labels_and_tied_schedules(self):
        save_report(self.engine, self.out)
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertNotIn(self.engine.symbol, html)
        payload = re.search(
            r'<script id="data" type="application/json">(.+?)</script>', html, re.DOTALL
        )
        data = json.loads(payload[1])
        self.assertEqual(data["symbol"], self.engine.symbol)
        self.assertEqual(data["below"], 0)
        self.assertEqual(data["ties"], 2)
        self.assertEqual(data["median"], 0)
        self.assertEqual(data["periods"][0]["sessions"], 1)

    def test_render_failure_preserves_previous_report(self):
        original = self.out / "prices.csv"
        original.write_text("previous run", encoding="utf-8")
        with (
            patch("report.plot_portfolio", side_effect=OSError("render failed")),
            self.assertRaisesRegex(OSError, "render failed"),
        ):
            save_report(self.engine, self.out)
        self.assertEqual(original.read_text(encoding="utf-8"), "previous run")
        self.assertEqual(list(self.out.iterdir()), [original])

    def test_single_tradable_day_has_no_timing_rank(self):
        engine = BacktestingEngine(prices([1, 2], [1, 3], [1, 0]))
        engine.run_backtest()
        study = TimingStudy(engine)
        self.assertIsNone(study.median)
        self.assertTrue(study.rotations.empty)
        self.assertTrue(study.attribution.periods.empty)
        save_report(engine, self.out, study=study)
        self.assertEqual((self.out / "cash_periods.csv").read_text().count("\n"), 1)
