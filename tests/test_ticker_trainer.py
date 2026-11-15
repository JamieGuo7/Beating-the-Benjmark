"""TickerModelTrainer end to end on a synthetic panel: no NaNs reach the model."""

import numpy as np
import pandas as pd
import pytest

from trader import config
from trader.data.features import engineer_panel
from trader.training.trainer import TickerModelTrainer, calendar_split

FEATURES = list(config.FEATURE_COLS)


@pytest.fixture(scope="module")
def panel():
    """
    The panel requires enough tickers to rank (MIN_CROSS_SECTION)
    and enough days to cover 252 days of warm-up plus all three splits.
    """
    rng = np.random.default_rng(42)
    n = 1400
    n_tickers = config.MIN_CROSS_SECTION + 10
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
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
    return engineer_panel(pd.concat(frames, ignore_index=True))


@pytest.fixture
def ticker_data(panel):
    return panel[panel["Ticker"] == "T000"].copy()


@pytest.fixture
def trainer(panel, tmp_path):
    return TickerModelTrainer(
        feature_cols=FEATURES,
        target_col=config.TARGET_COL,
        split_dates=calendar_split(panel, FEATURES, config.TARGET_COL,
                                   config.TRAIN_RATIO, config.VAL_RATIO),
        models_dir=tmp_path / "models",
        plots_dir=tmp_path / "plots",
        window=config.WINDOW,
        horizon=config.FORECAST_HORIZON_DAYS,
        epochs=2,
    )


def test_sequences_are_built_from_rows_without_nan(trainer, ticker_data):
    _, _, _, df_truncated = trainer.prepare_data(ticker_data)
    assert df_truncated[FEATURES].notna().all().all()


def test_forecast_input_has_no_nan(trainer, ticker_data):
    """generate_forecast reads the last `window` rows of the full frame."""
    _, _, df_full, _ = trainer.prepare_data(ticker_data)
    assert df_full[FEATURES].tail(trainer.window).notna().all().all()


def test_full_pipeline_produces_a_forecast(trainer, ticker_data):
    results = trainer.train("T000", ticker_data)
    assert np.isfinite(results["forecast_return"])
