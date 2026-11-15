"""
Tests for `engineer_panel`. The key one is TestPerTickerIsolation: calling
`engineer_features` on the whole long-format panel mixes tickers inside every
rolling window, and nothing errors when it happens.
"""

import numpy as np
import pandas as pd
import pytest

from trader import config
from trader.data.features import (
    engineer_panel,
    engineer_features,
    RAW_SUFFIX,
    TOTAL_TARGET_COL,
    RESIDUAL_TARGET_COL,
)


@pytest.fixture(scope="module")
def panel():
    """Synthetic tickers sharing one market factor, with betas rising 0.5 -> 2.0."""
    rng = np.random.default_rng(7)
    n = 900
    n_tickers = config.MIN_CROSS_SECTION + 10
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    market = rng.normal(0.0004, 0.010, n)

    frames = []
    for i in range(n_tickers):
        beta = 0.5 + 1.5 * (i / n_tickers)
        close = 100 * np.cumprod(1 + beta * market + rng.normal(0.0001, 0.015, n))
        frames.append(pd.DataFrame({
            "Date": dates, "Ticker": f"T{i:03d}",
            "Open": close * 0.99, "High": close * 1.01, "Low": close * 0.98, "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, n),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def engineered(panel):
    return engineer_panel(panel)


def one_ticker(df, ticker):
    return df[df.Ticker == ticker].sort_values("Date").reset_index(drop=True)


def assert_matches_solo(panel, engineered, ticker, cols, suffix=""):
    """Each feature from the panel equals what the ticker gets engineered alone."""
    solo = engineer_features(one_ticker(panel, ticker))
    from_panel = one_ticker(engineered, ticker)
    for col in cols:
        pd.testing.assert_series_equal(solo[col], from_panel[col + suffix],
                                       check_names=False, obj=f"{ticker}.{col}")


class TestPerTickerIsolation:

    def test_per_ticker_features_match_solo_computation(self, panel, engineered):
        cols = ["ret_21d", "dist_high52w", "realised_vol", "amihud",
                "dollar_vol", "adx_slope", "max_ret_21d"]
        for ticker in ["T000", "T030", "T059"]:
            assert_matches_solo(panel, engineered, ticker, cols, suffix=RAW_SUFFIX)

    def test_row_order_does_not_change_features(self, panel, engineered):
        shuffled = engineer_panel(panel.sample(frac=1.0, random_state=3))
        a = engineered.sort_values(["Ticker", "Date"]).reset_index(drop=True)
        b = shuffled.sort_values(["Ticker", "Date"]).reset_index(drop=True)
        for col in config.FEATURE_COLS:
            pd.testing.assert_series_equal(a[col], b[col], obj=col)


def test_removing_future_bars_changes_no_past_feature(panel, engineered):
    cut = panel.Date.quantile(0.7)
    trunc = engineer_panel(panel[panel.Date <= cut])
    merged = engineered.merge(trunc, on=["Date", "Ticker"], suffixes=("_f", "_t"))
    assert len(merged) > 1000

    for col in config.FEATURE_COLS:
        diff = (merged[col + "_f"] - merged[col + "_t"]).abs().max()
        assert pd.isna(diff) or diff < 1e-9, f"{col} changed when future bars were removed ({diff})"


class TestCrossSectionalRank:

    def test_ranks_are_centred_and_bounded(self, engineered):
        for col in config.FEATURE_COLS:
            vals = engineered[col].dropna()
            assert vals.min() >= -0.5 and vals.max() <= 0.5, col
            # Uniform on [-0.5, 0.5] has sd 0.2887; ear_2d isn't uniform (mostly 0).
            if col != 'ear_2d':
                assert abs(vals.std() - 0.2887) < 0.02, f"{col} sd {vals.std()}"

    def test_rank_preserves_order_within_a_date(self, engineered):
        day = engineered[engineered.Date == engineered.Date.iloc[len(engineered) // 2]]
        for col in config.FEATURE_COLS:
            sub = day.dropna(subset=[col, col + RAW_SUFFIX])
            if len(sub) >= 10:
                assert sub[col].corr(sub[col + RAW_SUFFIX], method="spearman") == pytest.approx(1.0), col

    def test_raw_values_are_kept(self, engineered):
        for col in config.FEATURE_COLS:
            assert col + RAW_SUFFIX in engineered.columns, col

    def test_rank_false_leaves_features_in_their_own_units(self, panel):
        unranked = engineer_panel(panel, rank=False)
        assert_matches_solo(panel, unranked, "T007", ["realised_vol", "ret_21d", "amihud"])
        assert "realised_vol" + RAW_SUFFIX not in unranked.columns


class TestTargets:

    def test_both_targets_are_always_produced(self, engineered):
        assert {TOTAL_TARGET_COL, RESIDUAL_TARGET_COL} <= set(engineered.columns)

    def test_residual_is_zero_mean_each_day(self, engineered):
        assert engineered.groupby("Date")[RESIDUAL_TARGET_COL].mean().dropna().abs().max() < 1e-9

    def test_residual_removes_market_variance(self, engineered):
        both = engineered.dropna(subset=[TOTAL_TARGET_COL, RESIDUAL_TARGET_COL])
        assert both[RESIDUAL_TARGET_COL].var() < both[TOTAL_TARGET_COL].var()

    def test_rejects_unknown_target_mode(self, panel):
        with pytest.raises(ValueError, match="target_mode"):
            engineer_panel(panel.head(100), target_mode="excess")


class TestBeta:

    def test_beta_ranks_tickers_by_their_true_beta(self, engineered):
        last = engineered.sort_values("Date").groupby("Ticker").last()
        est = last["beta_252" + RAW_SUFFIX].dropna()
        true_order = est.index.str[1:].astype(int)
        assert est.reset_index(drop=True).corr(pd.Series(true_order, dtype=float), method="spearman") > 0.9

    def test_rejects_a_frame_without_ticker(self, panel):
        with pytest.raises(ValueError, match="long-format"):
            engineer_panel(panel.drop(columns=["Ticker"]).head(100))


class TestAnnouncementReturn:
    """`ear_2d` must only read bars from after a release was public."""

    TICKER = "T005"
    ANNOUNCED = pd.Timestamp("2021-03-10")  # a Wednesday, so day one is the 11th

    def engineer(self, panel):
        announcements = pd.DataFrame({"Ticker": [self.TICKER], "ann_date": [self.ANNOUNCED]})
        out = engineer_panel(panel, feature_cols=["ret_5d", "ear_2d"], announcements=announcements)
        return out[out.Ticker == self.TICKER].set_index("Date")

    @pytest.fixture(scope="class")
    def announced(self, panel):
        return self.engineer(panel)

    @staticmethod
    def value(df, date):
        return df.loc[pd.Timestamp(date), f"ear_2d{RAW_SUFFIX}"]

    def test_nothing_before_day_one(self, announced):
        assert np.isnan(self.value(announced, "2021-03-10"))

    def test_is_the_two_day_excess_return_ending_on_day_one(self, announced):
        days = announced.loc["2021-03-10":"2021-03-11"]
        assert self.value(announced, "2021-03-11") == pytest.approx((days["log_ret"] - days["mkt_ret"]).sum())

    def test_a_later_price_cannot_change_it(self, panel, announced):
        changed = panel.copy()
        after = (changed.Ticker == self.TICKER) & (changed.Date > "2021-03-11")
        changed.loc[after, ["Open", "High", "Low", "Close"]] *= 3
        assert self.value(self.engineer(changed), "2021-03-11") == pytest.approx(self.value(announced, "2021-03-11"))

    def test_carried_while_fresh_then_dropped(self, announced):
        assert self.value(announced, "2021-04-09") == self.value(announced, "2021-03-11")  # 29 days on
        assert np.isnan(self.value(announced, "2021-04-13"))                               # 33 days on

    def test_no_news_ranks_mid_universe(self, announced):
        assert announced.loc[pd.Timestamp("2021-03-10"), "ear_2d"] == 0
