import numpy as np
import pandas as pd

from trader.backtesting.backtest import rebalance_dates, top_fraction_weights
from trader.data.sources import shares
from trader.portfolio.covariance import CovarianceCalculator


def _prices(n_days, n_tickers, seed=0):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.01, size=(n_days, n_tickers))
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    return pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), index=dates,
                        columns=[f"T{i}" for i in range(n_tickers)])


class TestRebalanceDates:
    def test_dates_are_trading_days_spaced_by_the_horizon(self):
        days = pd.bdate_range("2025-11-03", periods=100)
        dates = rebalance_dates(days, "2025-11-03", days[-1], every=21)

        assert dates[0] == days[0]
        assert all(d in days for d in dates)
        assert [days.get_loc(d) for d in dates] == [0, 21, 42, 63, 84]

    def test_start_on_a_non_trading_day_moves_to_the_next_one(self):
        days = pd.bdate_range("2025-11-03", periods=30)
        # 2025-11-08 is a Saturday.
        dates = rebalance_dates(days, "2025-11-08", days[-1], every=21)

        assert dates[0] == pd.Timestamp("2025-11-10")

    def test_long_format_dates_are_deduplicated(self):
        days = pd.bdate_range("2025-11-03", periods=50)
        long_format = pd.Series(list(days) * 3)

        assert rebalance_dates(long_format, days[0], days[-1], every=21) == [days[0], days[21], days[42]]


class TestCovariance:
    def test_shrunk_covariance_is_invertible_with_more_tickers_than_days(self):
        prices = _prices(n_days=60, n_tickers=120)
        calc = CovarianceCalculator()

        sample = calc.from_prices(prices, trading_days=21)
        shrunk = calc.from_prices(prices, trading_days=21, shrinkage=True)

        assert np.linalg.matrix_rank(sample.values) < 120
        assert np.linalg.eigvalsh(shrunk.values).min() > 0

    def test_covariance_scales_with_the_horizon(self):
        prices = _prices(n_days=300, n_tickers=5)
        calc = CovarianceCalculator()

        monthly = calc.from_prices(prices, trading_days=21, shrinkage=True)
        annual = calc.from_prices(prices, trading_days=252, shrinkage=True)

        np.testing.assert_allclose(annual.values, monthly.values * 12)


def test_shares_load_keeps_the_newest_figure_across_files(tmp_path):
    pd.DataFrame({"date": ["2025-01-01", "2025-01-01"], "ticker": ["A", "B"],
                  "shares": [100, 50]}).to_csv(tmp_path / "shares_outstanding.csv", index=False)
    pd.DataFrame({"date": ["2026-11-15", "2026-11-15"], "ticker": ["A", "C"],
                  "shares": [200, 7]}).to_csv(tmp_path / "shares_outstanding_2026-11-15.csv", index=False)

    loaded = shares.load(tmp_path)

    assert loaded.to_dict() == {"A": 200, "B": 50, "C": 7}


def test_shares_update_only_fetches_missing_tickers_and_never_overwrites(tmp_path, monkeypatch):
    pd.DataFrame({"date": ["2025-01-01"], "ticker": ["A"],
                  "shares": [100]}).to_csv(tmp_path / "shares_outstanding.csv", index=False)
    asked = []
    monkeypatch.setattr(shares, "fetch", lambda tickers: asked.extend(tickers) or {"B": 5})

    shares.update(tmp_path, tickers=["A", "B"])

    assert asked == ["B"]
    assert shares.load(tmp_path).to_dict() == {"A": 100, "B": 5}
    assert pd.read_csv(tmp_path / "shares_outstanding.csv")["ticker"].tolist() == ["A"]


def test_top_fraction_weights_hold_the_highest_forecasts_equally():
    dates = pd.to_datetime(["2025-11-03", "2025-12-03"])
    forecasts = pd.DataFrame(
        [[5.0, 1.0, 3.0, -2.0, 0.5, 4.0, 2.0, 1.5, -1.0, 0.0],
         [np.nan, 9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
        index=dates, columns=list("ABCDEFGHIJ"),
    )

    weights = top_fraction_weights(forecasts, fraction=0.2)

    assert weights.loc[dates[0]][weights.loc[dates[0]] > 0].to_dict() == {"A": 0.5, "F": 0.5}
    # Nine forecasts on the second date: the top fifth rounds up to two names, and A has none.
    assert weights.loc[dates[1]][weights.loc[dates[1]] > 0].to_dict() == {"B": 0.5, "J": 0.5}
    assert list(weights.columns) == list(forecasts.columns)
