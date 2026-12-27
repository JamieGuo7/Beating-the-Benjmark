import numpy as np
import pandas as pd
import pytest

from trader.evaluation.performance import (
    compare_to_benchmark, excess_returns, performance_metrics)


def curve(returns):
    dates = pd.bdate_range("2026-01-01", periods=len(returns) + 1)
    return pd.Series(np.cumprod([1.0, *(1 + np.array(returns))]), index=dates)


def test_sortino_counts_identical_losses_as_risk():
    # Every down day is -2%, so their std is 0 but the downside risk is not.
    m = performance_metrics(curve([0.01, -0.02, 0.01, -0.02]))
    expected = -0.005 * 252 / (np.sqrt(0.0002) * np.sqrt(252))
    assert m["sortino"] == pytest.approx(expected)


def test_risk_free_series_uses_the_previous_days_rate():
    equity = curve([0.0, 0.0])
    rates = pd.Series([0.0252, 0.0504, 0.99], index=equity.index)
    rates.loc[equity.index[0] - pd.Timedelta(days=1)] = 0.0
    assert excess_returns(equity, rates).tolist() == pytest.approx([-0.0001, -0.0002])


def test_holding_only_cash_has_no_alpha():
    bench = curve([0.01, -0.02, 0.015, 0.003])
    cash = curve([0.0252 / 252] * 4)
    assert compare_to_benchmark(cash, bench, 0.0252)["alpha_annualised"] == pytest.approx(0, abs=1e-9)
