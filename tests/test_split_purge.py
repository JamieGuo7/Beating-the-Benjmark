# Train/val/test should not leak and should split every ticker on the same dates. 

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from trader.training.trainer import TickerModelTrainer, calendar_split

WINDOW = 30
HORIZON = 21
TARGET = "target"
CALENDAR = pd.date_range("2015-01-01", periods=3000, freq="B")
SPLIT_DATES = (CALENDAR[2400], CALENDAR[2700])


def split(dates):
    df_full = pd.DataFrame({"close": 1.0}, index=dates)
    df_truncated = df_full.iloc[:-HORIZON]
    y = np.arange(WINDOW, len(df_truncated))
    X = np.stack([np.arange(t - WINDOW, t) for t in y])[..., None]
    trainer = TickerModelTrainer(["a"], TARGET, SPLIT_DATES, window=WINDOW, horizon=HORIZON)
    return trainer.split_data(X, y, df_full, df_truncated), df_full


def touched(X, y, df_full):
    """Which dates a split reads, inputs and labels."""
    rows = set(X.ravel().tolist())
    for t in y:
        rows.update(range(t, t + HORIZON + 1))
    return set(df_full.index[sorted(rows)])


@pytest.mark.parametrize("dates", [
    CALENDAR,
    CALENDAR[1500:],                        # late starter
    CALENDAR.delete(range(2395, 2405)),     # gap across a boundary
], ids=["full", "late_starter", "gap_at_boundary"])
def test_no_bar_is_shared_between_splits(dates):
    splits, df_full = split(dates)
    for a, b in combinations([touched(X, y, df_full) for X, y in splits], 2):
        assert not a & b


def test_every_ticker_uses_the_same_dates():
    for dates in (CALENDAR, CALENDAR[1500:]):
        (_, _, (X_test, _)), df_full = split(dates)
        assert df_full.index[X_test[0, 0, 0]] == SPLIT_DATES[1]


def test_the_gap_at_each_boundary_is_exactly_window_plus_horizon():
    ((_, y_train), (_, y_val), (_, y_test)), _ = split(CALENDAR)
    assert y_val[0] - y_train[-1] == WINDOW + HORIZON + 1
    assert y_test[0] - y_val[-1] == WINDOW + HORIZON + 1


@pytest.mark.parametrize("dates, gone", [
    (CALENDAR[2450:], "train"),     # listed after the training period
    (CALENDAR[:2600], "test"),      # delisted before the test period
], ids=["late_starter", "delisted"])
def test_a_ticker_missing_a_split_raises(dates, gone):
    with pytest.raises(ValueError, match=f"Not enough history.*{gone}=0"):
        split(dates)


class TestCalendarSplit:
    @pytest.fixture
    def panel(self):
        """1000 days of OLD, plus NEW which only has the last 200."""
        dates = pd.date_range("2015-01-01", periods=1000, freq="B")
        old = pd.DataFrame({"Date": dates, "Ticker": "OLD", TARGET: 0.0})
        return pd.concat([old, old.tail(200).assign(Ticker="NEW")], ignore_index=True)

    @staticmethod
    def dates_of(panel):
        return calendar_split(panel, [], TARGET, 0.80, 0.10)

    def test_ratios_are_of_trading_days(self, panel):
        assert self.dates_of(panel) == (panel["Date"][800], panel["Date"][900])

    def test_a_late_starter_does_not_move_the_dates(self, panel):
        assert self.dates_of(panel) == self.dates_of(panel[panel["Ticker"] == "OLD"])

    def test_dates_with_no_usable_row_do_not_count(self, panel):
        panel.loc[panel["Date"] > panel["Date"][899], TARGET] = np.nan
        assert self.dates_of(panel)[1] == panel["Date"][810]
