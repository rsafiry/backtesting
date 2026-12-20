"""Record a local price snapshot and the parameters needed to repeat a run."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

PARAMETERS = ("cash", "allocation", "commission_bps", "slippage_bps", "risk_free_rate")


def _digest(directory: Path) -> str:
    return sha256((directory / "prices.csv").read_bytes()).hexdigest()


def write_snapshot(engine, directory: Path) -> None:
    run = {
        "version": 1,
        "symbol": engine.symbol,
        "start": engine.history.index[0].date().isoformat(),
        "windows": engine.windows,
        "cash": engine.initial_cash,
        "allocation": engine.allocation,
        "commission_bps": engine.commission_bps,
        "slippage_bps": engine.slippage_bps,
        "risk_free_rate": engine.risk_free_rate,
        "prices_sha256": _digest(directory),
    }
    (directory / "run.json").write_text(
        json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_snapshot(directory: Path) -> dict:
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    keys = {"version", "symbol", "start", "windows", "prices_sha256", *PARAMETERS}
    if not isinstance(run, dict) or set(run) != keys or run["version"] != 1:
        raise ValueError("Invalid or unsupported run.json.")
    if not isinstance(run["symbol"], str) or not run["symbol"].strip():
        raise ValueError("Invalid symbol in run.json.")
    if not isinstance(run["start"], str) or len(run["start"]) != 10:
        raise ValueError("Invalid start date in run.json.")
    windows = run["windows"]
    if windows is not None and not (
        isinstance(windows, list)
        and len(windows) == 2
        and all(type(n) is int for n in windows)
        and 0 < windows[0] < windows[1]
    ):
        raise ValueError("Invalid SMA windows in run.json.")
    for key in PARAMETERS:
        if type(run[key]) not in (int, float) or not isfinite(run[key]):
            raise ValueError(f"Invalid {key} in run.json.")
    if run["prices_sha256"] != _digest(directory):
        raise ValueError("prices.csv does not match the SHA-256 recorded in run.json.")
    return run
