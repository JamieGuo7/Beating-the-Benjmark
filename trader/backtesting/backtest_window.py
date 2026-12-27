# This script derives a run's backtest window from the data.

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

__all__ = [
    "run_data_cutoff",
    "backtest_window",
    "assert_out_of_sample",
    "ContaminatedBacktest",
]


class ContaminatedBacktest(ValueError):
    """A backtest period that starts at or before its Model Set's data cutoff."""


def run_data_cutoff(run_dir) -> tuple[pd.Timestamp, str]:
    """
    The cutoff is the last day before the hold out period (or backtest period).

    Returns (cutoff, source), where source is "manifest" for runs that
    recorded it and "reconstructed" for the older runs that did not.

    We can retrieve the cutoff since `generate_forecast` stamps each ticker's
    forward Forecast with `last row + horizon business days`.
    """
    run_dir = Path(run_dir)

    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        cutoff = manifest.get("data_cutoff")
        if cutoff:
            return pd.Timestamp(cutoff), "manifest"

    results_path = run_dir / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(
            f"{run_dir.name} has neither a manifest.json nor a results.csv, so "
            f"there is no way to establish what data it trained on. It cannot "
            f"be backtested safely."
        )

    results = pd.read_csv(results_path)
    if "target_date" not in results.columns:
        raise ValueError(
            f"{run_dir.name}/results.csv has no `target_date` column, so its "
            f"data cutoff cannot be reconstructed."
        )

    horizon = _horizon_for(run_dir)
    # The bulk of the universe shares one cutoff; a handful of tickers whose
    # price history goes stale earlier trail behind. The run's cutoff is the
    # latest bar *any* model saw, because that is what bounds contamination.
    last_bars = pd.to_datetime(results["target_date"]) - pd.offsets.BDay(horizon)
    return last_bars.max().normalize(), "reconstructed"


def _horizon_for(run_dir) -> int:
    manifest_path = Path(run_dir) / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("forecast_horizon_days"):
            return int(manifest["forecast_horizon_days"])
    from trader.config import FORECAST_HORIZON_DAYS
    return FORECAST_HORIZON_DAYS


def backtest_window(run_dir, prices) -> tuple[pd.Timestamp, pd.Timestamp, dict]:
    cutoff, source = run_data_cutoff(run_dir)

    dates = pd.to_datetime(prices["Date"])
    start = cutoff + pd.offsets.BDay(1)
    end = dates.max().normalize()

    if start > end:
        raise ContaminatedBacktest(
            f"{Path(run_dir).name} trained through {cutoff.date()}, but the price "
            f"data ends {end.date()}. There is no out-of-sample period to test: "
            f"every available bar was already seen during training. Refresh the "
            f"data (python -m trader.data.collector) or train a run with an "
            f"earlier data_cutoff."
        )

    info = {
        "run": Path(run_dir).name,
        "data_cutoff": str(cutoff.date()),
        "cutoff_source": source,
        "data_start": str(dates.min().normalize().date()),
        "data_end": str(end.date()),
        "test_start": str(start.date()),
        "test_end": str(end.date()),
        # Distinct trading days, not rows - `prices` is long format, so a
        # plain row count multiplies by the number of tickers.
        "n_test_days": int(dates[(dates > cutoff) & (dates <= end)].nunique()),
    }
    return start, end, info


def assert_out_of_sample(run_dir, test_start, test_end=None) -> None:
    cutoff, source = run_data_cutoff(run_dir)
    test_start = pd.Timestamp(test_start)

    if test_start <= cutoff:
        overlap_end = min(pd.Timestamp(test_end), cutoff) if test_end else cutoff
        raise ContaminatedBacktest(
            f"{Path(run_dir).name} trained on data through {cutoff.date()} "
            f"({source}), but the requested backtest starts "
            f"{test_start.date()} - on or before that. The period "
            f"{test_start.date()} to {overlap_end.date()} was part of training, "
            f"so any result over it is lookahead, not evidence. Start the "
            f"backtest after {cutoff.date()}."
        )
