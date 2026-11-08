"""
Tests for trader/data/collector.py. No internet needed - Yahoo is faked with
`yahoo_frame`.

These catch problems that wouldn't throw an error on their own:
- a bad download being saved and quietly losing tickers
- a half-saved file being read as real data
- a delisted company's history going missing
- one failed step stopping the rest
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from trader import config
from trader.data import collector
from trader.data.collector import DataCollector, collect, collect_prices, price_file
from trader.data.sources import earnings, holdings

HOLDINGS_FILE = """iShares ESG Aware MSCI USA ETF
Fund Holdings as of,"Oct 16, 2026"
Inception Date,"Dec 01, 2016"
Shares Outstanding,"1"
Stock,"-"
Bond,"-"
Cash,"-"
Other,"-"

Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date
BRK B,BERKSHIRE,Financials,Equity,1,1,1,1,1,US,NYSE,USD,1,USD,-
BK,BANK OF NEW YORK,Financials,Equity,1,1,1,1,1,US,NYSE,USD,1,USD,-
NEW,NEW MEMBER,Energy,Equity,1,1,1,1,1,US,NYSE,USD,1,USD,-
USD,CASH,Cash,Cash,1,1,1,1,1,US,-,USD,1,USD,-
"""


def yahoo_frame(tickers, empty=()):
    """Fake Yahoo download. Tickers in `empty` have no data."""
    columns = pd.MultiIndex.from_product(
        [["Close", "High", "Low", "Open", "Volume"], tickers], names=["Price", "Ticker"]
    )
    index = pd.bdate_range(end="2026-10-30", periods=40, name="Date")
    frame = pd.DataFrame(1.0, index=index, columns=columns)
    for ticker in empty:
        frame.loc[:, (slice(None), ticker)] = np.nan
    return frame


class TestPriceFile:
    def test_newest_dated_file_wins_over_the_legacy_one(self, tmp_path):
        for name in ["esgu_ohlcv_daily.csv", "esgu_ohlcv_2026-09-01.csv", "esgu_ohlcv_2026-11-01.csv"]:
            (tmp_path / name).touch()
        assert price_file(price_dir=tmp_path).name == "esgu_ohlcv_2026-11-01.csv"

    def test_legacy_file_until_a_dated_one_exists(self, tmp_path):
        assert price_file(price_dir=tmp_path).name == "esgu_ohlcv_daily.csv"

    def test_partial_and_backup_files_are_never_a_vintage(self, tmp_path):
        (tmp_path / "esgu_ohlcv_2026-09-01.csv").touch()
        (tmp_path / "esgu_ohlcv_2026-11-01.partial").touch()
        (tmp_path / "esgu_ohlcv_daily.backup.csv").touch()
        assert price_file(price_dir=tmp_path).name == "esgu_ohlcv_2026-09-01.csv"

    def test_config_pin_beats_newest(self, tmp_path, monkeypatch):
        (tmp_path / "esgu_ohlcv_2026-09-01.csv").touch()
        (tmp_path / "esgu_ohlcv_2026-11-01.csv").touch()
        monkeypatch.setattr(config, "PRICE_VINTAGE", "2026-09-01")
        assert price_file(price_dir=tmp_path).name == "esgu_ohlcv_2026-09-01.csv"

    def test_a_pinned_vintage_that_is_gone_is_an_error_not_a_fallback(self, tmp_path):
        (tmp_path / "esgu_ohlcv_2026-11-01.csv").touch()
        with pytest.raises(FileNotFoundError):
            price_file("2026-09-01", price_dir=tmp_path)


class TestTidy:
    def test_long_format_in_the_order_the_pipeline_reads(self):
        tidy = DataCollector(["A", "B"]).tidy(yahoo_frame(["A", "B"]))
        assert list(tidy.columns) == ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
        assert len(tidy) == 80

    def test_rows_from_before_a_ticker_listed_are_dropped(self):
        frame = yahoo_frame(["A", "NEW"], empty=["NEW"])
        frame.iloc[5:, frame.columns.get_level_values("Ticker") == "NEW"] = 1.0
        tidy = DataCollector(["A", "NEW"]).tidy(frame)
        assert len(tidy[tidy["Ticker"] == "NEW"]) == 35

    def test_a_stray_bar_for_a_delisted_ticker_counts_as_no_data(self):
        frame = yahoo_frame(["A", "EA"], empty=["EA"])
        frame.iloc[-1:, frame.columns.get_level_values("Ticker") == "EA"] = 1.0
        assert set(DataCollector(["A", "EA"]).tidy(frame)["Ticker"]) == {"A"}


class TestCollectPrices:
    def test_saves_a_dated_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(collector.yf, "download", lambda tickers, **_: yahoo_frame(tickers))
        collect_prices(["A", "B"], price_dir=tmp_path)

        saved = pd.read_csv(tmp_path / f"esgu_ohlcv_{date.today().isoformat()}.csv")
        assert set(saved["Ticker"]) == {"A", "B"}
        assert not list(tmp_path.glob("*.partial"))

    def test_a_vintage_already_saved_today_is_left_alone(self, tmp_path, monkeypatch):
        path = tmp_path / f"esgu_ohlcv_{date.today().isoformat()}.csv"
        path.write_text("kept")
        monkeypatch.setattr(collector.yf, "download", lambda *a, **k: pytest.fail("downloaded"))

        collect_prices(["A"], price_dir=tmp_path)
        assert path.read_text() == "kept"

    def test_a_ticker_that_comes_back_on_retry_is_kept(self, tmp_path, monkeypatch):
        calls = []

        def download(tickers, **_):
            calls.append(tickers)
            return yahoo_frame(tickers, empty=["B"] if len(calls) == 1 else [])

        monkeypatch.setattr(collector.yf, "download", download)
        clean, missing = DataCollector(["A", "B"]).collect()
        assert set(clean["Ticker"]) == {"A", "B"} and missing == []

    def test_a_few_dead_tickers_are_reported_and_saved_around(self, tmp_path, monkeypatch):
        tickers = [f"T{i}" for i in range(100)]
        monkeypatch.setattr(collector.yf, "download",
                            lambda t, **_: yahoo_frame(t, empty=[x for x in t if x == "T0"]))

        assert "['T0']" in collect_prices(tickers, price_dir=tmp_path)
        assert len(list(tmp_path.glob("esgu_ohlcv_*.csv"))) == 1

    def test_a_bad_download_saves_nothing(self, tmp_path, monkeypatch):
        tickers = [f"T{i}" for i in range(100)]
        dead = tickers[:50]
        monkeypatch.setattr(collector.yf, "download",
                            lambda t, **_: yahoo_frame(t, empty=[x for x in t if x in dead]))

        with pytest.raises(ValueError, match="nothing saved"):
            collect_prices(tickers, price_dir=tmp_path)
        assert not list(tmp_path.iterdir())


class TestCarryForward:
    @pytest.fixture
    def previous(self, tmp_path):
        """An old price file with a normal ticker, a delisted one and a renamed one."""
        rows = [(d, t, 1.0, 1.0, 1.0, 9.0, 1.0) for d in ["2026-01-01", "2026-01-02"] for t in ["A", "DEAD", "BK"]]
        frame = pd.DataFrame(rows, columns=collector.COLUMNS)
        frame.to_csv(tmp_path / "esgu_ohlcv_2026-01-02.csv", index=False)
        return tmp_path

    def saved(self, price_dir):
        return pd.read_csv(price_dir / f"esgu_ohlcv_{date.today().isoformat()}.csv")

    def test_a_delisted_ticker_keeps_its_history(self, previous, monkeypatch):
        monkeypatch.setattr(collector.yf, "download", lambda t, **_: yahoo_frame(t))
        message = collect_prices(["A"], price_dir=previous)

        assert len(self.saved(previous).query("Ticker == 'DEAD'")) == 2
        assert "carried forward: ['DEAD']" in message

    def test_a_renamed_ticker_is_not_kept_as_a_second_company(self, previous, monkeypatch):
        monkeypatch.setattr(collector.yf, "download", lambda t, **_: yahoo_frame(t))
        collect_prices(["A", "BNY"], price_dir=previous)
        assert "BK" not in set(self.saved(previous)["Ticker"])

    def test_a_downloaded_ticker_uses_the_new_prices_not_the_old(self, previous, monkeypatch):
        monkeypatch.setattr(collector.yf, "download", lambda t, **_: yahoo_frame(t))
        collect_prices(["A"], price_dir=previous)
        assert set(self.saved(previous).query("Ticker == 'A'")["Close"]) == {1.0}

    def test_carrying_forward_cannot_hide_a_bad_download(self, previous, monkeypatch):
        tickers = [f"T{i}" for i in range(100)]
        monkeypatch.setattr(collector.yf, "download",
                            lambda t, **_: yahoo_frame(t, empty=t[:50] if len(t) == 100 else t))

        with pytest.raises(ValueError, match="nothing saved"):
            collect_prices(tickers, price_dir=previous)


class TestUniverse:
    @pytest.fixture
    def index_dir(self, tmp_path):
        (tmp_path / "esgu_holdings_2026-10-16.csv").write_text(HOLDINGS_FILE)
        (tmp_path / "esgu_tickers.txt").write_text("AAPL\nMMC\nGONE\n")
        return tmp_path

    def test_every_ticker_ever_seen_under_its_current_name(self, index_dir):
        universe = holdings.universe(index_dir, index_dir / "esgu_tickers.txt")
        assert universe == ["AAPL", "BNY", "BRK-B", "GONE", "MRSH", "NEW"]

    def test_cash_lines_are_not_tickers(self, index_dir):
        held = holdings.read(index_dir / "esgu_holdings_2026-10-16.csv")
        assert "USD" not in set(held["Ticker"])


class TestCollect:
    @pytest.fixture
    def steps(self, monkeypatch):
        ran = []

        def stub(name, fails=False):
            def step(*_):
                ran.append(name)
                if fails:
                    raise ValueError("boom")
                return "fine"
            return step

        monkeypatch.setattr(collector, "trust_local_ca", lambda: None)
        monkeypatch.setattr(collector.holdings, "snapshot", lambda: type("P", (), {"name": ran.append("holdings")}))
        monkeypatch.setattr(collector, "collect_prices", stub("prices"))
        monkeypatch.setattr(collector.benchmark, "update", stub("benchmark"))
        monkeypatch.setattr(collector.regime, "update", stub("regime"))
        monkeypatch.setattr(collector.earnings, "update", stub("earnings"))
        return ran, stub, monkeypatch

    def test_holdings_run_first_because_they_set_the_universe(self, steps):
        ran, _, _ = steps
        assert collect() == []
        assert ran == ["holdings", "prices", "benchmark", "regime", "earnings"]

    def test_one_failure_does_not_stop_the_rest(self, steps, capsys):
        ran, stub, monkeypatch = steps
        monkeypatch.setattr(collector, "collect_prices", stub("prices", fails=True))

        assert collect() == ["prices"]
        assert ran[-1] == "earnings"
        assert "FAILED  boom" in capsys.readouterr().out

    def test_earnings_can_be_skipped(self, steps):
        ran, _, _ = steps
        collect(skip_earnings=True)
        assert "earnings" not in ran


class TestEarningsLoad:
    def test_scheduled_releases_are_dropped_and_dates_are_new_york(self, tmp_path):
        (tmp_path / "AAPL.csv").write_text(
            "earnings_ts,EPS Estimate,Reported EPS,Surprise(%)\n"
            "2026-11-02 21:00:00+00:00,1.98,,\n"
            "2026-07-31 01:30:00+00:00,1.5,1.6,6.6\n"
        )
        loaded = earnings.load(tmp_path)
        assert loaded["ann_date"].tolist() == [pd.Timestamp("2026-07-30")]
