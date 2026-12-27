"""
Splits the calendar into train, validation and test years.

For each test year Y (example: 2025):
- Train:      everything up to the end of year Y-2   (2015 to 2023)
- Validation: year Y-1                               (2024)
- Test:       year Y, every 21st trading day         (2025)

Then move on a year and refit, so training keeps growing.

Purge: a row's target is its return over the next 21 trading days. If that runs
past the end of its split, the row is dropped, so each split loses its last 21
days. Features only look backward, so they can use earlier splits.

Cutoff: no target here ends after DATA_CUTOFF. The held-out year after it has
its own function, heldout_fold.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trader.v3 import spec


@dataclass
class Fold:
    year: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def describe(self, dates):
        span = lambda idx: f"{dates[idx[0]].date()}..{dates[idx[-1]].date()} ({len(idx)})"
        return (f"{self.year}: train {span(self.train)}  val {span(self.val)}  "
                f"test {span(self.test)}")


def _inside(lo, hi, horizon, stride=1):
    """Dates t in the split [lo, hi) whose target end t+horizon is also before hi."""
    t = np.arange(lo, max(lo, hi - horizon))
    return t[(t - lo) % stride == 0]


def walk_forward(dates: pd.DatetimeIndex, first_valid: int, cutoff=spec.CUTOFF,
                 horizon=spec.HORIZON, min_train_years=spec.MIN_TRAIN_YEARS,
                 stride=spec.TRAIN_STRIDE, every=spec.REBALANCE_EVERY) -> list[Fold]:
    cutoff = pd.Timestamp(cutoff)
    # Index of the first date after the cutoff: past it nothing exists, as far
    # as walk-forward is concerned.
    end = int(dates.searchsorted(cutoff, side='right'))
    start_date = dates[first_valid]

    folds = []
    for year in range(start_date.year + 1, cutoff.year + 1):
        v0 = int(dates.searchsorted(pd.Timestamp(f"{year - 1}-01-01")))
        t0 = int(dates.searchsorted(pd.Timestamp(f"{year}-01-01")))
        t1 = min(int(dates.searchsorted(pd.Timestamp(f"{year + 1}-01-01"))), end)
        if (dates[v0] - start_date).days < 365 * min_train_years or t0 >= t1:
            continue
        test = _inside(t0, t1, horizon, every)
        folds.append(Fold(year, _inside(first_valid, v0, horizon, stride),
                          _inside(v0, t0, horizon, stride), test))
    return folds


def heldout_fold(dates: pd.DatetimeIndex, first_valid: int, cutoff=spec.CUTOFF,
                 horizon=spec.HORIZON, stride=spec.TRAIN_STRIDE,
                 every=spec.REBALANCE_EVERY) -> Fold:
    """Train and validate up to the cutoff, test the year after it. Opens the lockbox."""
    cutoff = pd.Timestamp(cutoff)
    end = int(dates.searchsorted(cutoff, side='right'))
    v0 = int(dates.searchsorted(cutoff - pd.DateOffset(years=1), side='right'))
    t1 = int(dates.searchsorted(cutoff + pd.DateOffset(years=1), side='right'))
    return Fold(cutoff.year + 1, _inside(first_valid, v0, horizon, stride),
                _inside(v0, end, horizon, stride), _inside(end, t1, horizon, every))
