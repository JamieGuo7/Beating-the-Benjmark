"""
Replay a Model Training Run over the period after its data cutoff.

Run it:

    python -m trader.backtesting.backtest                 # the run config.py names
    python -m trader.backtesting.backtest --run NAME      # any run under runs/

The models are frozen. At each Rebalance Date, using only bars up to that date:

    1. every ticker's saved LSTM forecasts its next 21-day return
    2. a covariance matrix is estimated from the previous year of prices
    3. market caps (shares x close) give the market-implied prior
    4. Black-Litterman blends prior and forecasts
    5. max-Sharpe, long-only, gives the weights

This writes weights and forecasts and nothing else. Performance is measured
from the weights by `python -m trader.analysis.rebuild_backtest`, which marks
them daily and charges costs on actual turnover.

Outputs, in runs/{run}/backtests/{start}_to_{end}/:
    weights_history.csv     Rebalance Date x ticker target weights
    forecasts_history.csv   Rebalance Date x ticker forecast, in percent
    backtest_info.json      the window and every setting used

and beside it, in {start}_to_{end}_top_decile/, the control: equal weights on
the top tenth of each date's forecasts, with no optimiser.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from trader import config
from trader.backtesting.backtest_window import backtest_window
from trader.data.collector import price_file
from trader.data.features import engineer_panel
from trader.data.sources import shares as shares_source
from trader.portfolio.covariance import CovarianceCalculator
from trader.portfolio.optimiser import PortfolioOptimiser

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Market cap assumed for a ticker with no shares outstanding on file.
FALLBACK_MCAP = 1e9

# Trading days of prices behind each covariance estimate.
COV_LOOKBACK = 252

# A ticker is only forecast if its newest bar is this recent, in calendar days.
# Delisted names keep their history in the price file, and without this their
# last 30 bars would go on producing a forecast, and a weight, forever.
MAX_STALE_DAYS = 5


# Share of the forecasts the control portfolio holds.
CONTROL_FRACTION = 0.1


def top_fraction_weights(forecasts, fraction=CONTROL_FRACTION):
    # Equal weights on each date's highest forecasts. 
    # This is the control for the portfolio optimiser.
    
    def one_date(row):
        row = row.dropna()
        top = row.nlargest(max(1, int(np.ceil(len(row) * fraction)))).index
        return pd.Series(1.0 / len(top), index=top)

    return forecasts.apply(one_date, axis=1).reindex(columns=forecasts.columns).fillna(0.0)


def rebalance_dates(trading_days, start, end, every):
    """Every `every`-th trading day from `start` to `end`, as real market days."""
    days = pd.DatetimeIndex(sorted(pd.to_datetime(pd.unique(trading_days))))
    days = days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
    return list(days[::every])


class BlackLittermanBacktester:
    """Turns one run's saved models into a weight for every ticker on every Rebalance Date."""

    def __init__(self, run_dir, prices, shares=None, tickers=None):
        """
        run_dir: a Model Training Run, with its manifest.json and results.csv.
        prices:  long-format OHLCV for the whole universe. Features are ranked
                 across it, so pass every ticker even when `tickers` is a subset.
        shares:  ticker -> shares outstanding. Missing tickers get FALLBACK_MCAP.
        tickers: which tickers to trade. Default: all the run has a model for.
        """
        self.run_dir = Path(run_dir)
        manifest_path = self.run_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{self.run_dir.name} has no manifest.json, so the features its "
                f"models expect, and their order, are unknown."
            )
        self.manifest = json.loads(manifest_path.read_text())
        self.feature_cols = self.manifest["feature_cols"]
        self.window = self.manifest["window"]
        self.horizon = self.manifest["forecast_horizon_days"]
        # Runs from before these keys existed trained on raw features and the total return.
        self.view_mode = self.manifest.get("target_mode", "total")
        rank = self.manifest.get("cross_sectional_rank", False)

        self.shares = pd.Series(dtype=float) if shares is None else shares

        results = pd.read_csv(self.run_dir / "results.csv").dropna(subset=["test_rmse"])
        self.rmses = dict(zip(results["ticker"], results["test_rmse"]))

        panel = engineer_panel(prices, feature_cols=self.feature_cols, rank=rank,
                               target_mode=self.view_mode)
        self.closes = panel.pivot(index="Date", columns="Ticker", values="Close").sort_index()

        # Training builds sequences from rows with every feature present, so inference does too.
        usable = panel.dropna(subset=self.feature_cols)[["Date", "Ticker"] + self.feature_cols]
        wanted = set(self.rmses) if tickers is None else set(tickers) & set(self.rmses)
        self.features = {t: g.sort_values("Date") for t, g in usable.groupby("Ticker") if t in wanted}

        self.models, self.preprocessors = self._load_model_set(sorted(self.features))
        self.tickers = sorted(self.models)

    def _load_model_set(self, tickers):
        import tensorflow as tf
        from trader.models.lstm import directional_loss

        models_dir = self.run_dir / "models"
        models, preprocessors = {}, {}
        for ticker in tickers:
            model_path = models_dir / f"lstm_{ticker}_best.keras"
            prep_path = models_dir / "preprocessors" / f"{ticker}_preprocessor.joblib"
            if model_path.exists() and prep_path.exists():
                models[ticker] = tf.keras.models.load_model(
                    model_path, custom_objects={"directional_loss": directional_loss}
                )
                preprocessors[ticker] = joblib.load(prep_path)
        print(f"[*] Loaded {len(models)} models from {self.run_dir.name}")
        return models, preprocessors

    def forecast_at(self, ticker, date):
        """The ticker's forecast 21-day return in percent, from bars up to `date`. None if it has too few or is stale."""
        rows = self.features[ticker]
        rows = rows[rows["Date"] <= date].tail(self.window)
        if len(rows) < self.window:
            return None
        if (date - rows["Date"].iloc[-1]).days > MAX_STALE_DAYS:
            return None

        X = rows[self.feature_cols].values.reshape(1, self.window, len(self.feature_cols))
        prep = self.preprocessors[ticker]
        pred = self.models[ticker](prep.transform(X), training=False).numpy()
        return float((np.exp(prep.inverse_transform_y(pred)[0]) - 1) * 100)

    def covariance_at(self, date, tickers):
        """Ledoit-Wolf covariance of 21-day returns from the year before `date`."""
        
        prices = self.closes.loc[:date, tickers].tail(COV_LOOKBACK + 1)
        return CovarianceCalculator().from_prices(prices, trading_days=self.horizon, shrinkage=True)

    def market_caps_at(self, date, tickers):
        """Shares outstanding x the latest close up to `date`."""
        close = self.closes.loc[:date, tickers].ffill().iloc[-1]
        return (self.shares.reindex(tickers) * close).fillna(FALLBACK_MCAP)

    def weights_at(self, date):
        """(weights, forecasts, objective used) for one Rebalance Date."""
        forecasts = {}
        for ticker in self.tickers:
            pred = self.forecast_at(ticker, date)
            if pred is not None and np.isfinite(pred):
                forecasts[ticker] = pred
        if len(forecasts) < 2:
            raise ValueError(f"Only {len(forecasts)} tickers have a forecast on {date.date()}.")

        tickers = list(forecasts)
        views = pd.DataFrame({
            "ticker": tickers,
            "forecast_return": [forecasts[t] for t in tickers],
            "test_rmse": [self.rmses[t] for t in tickers],
        })
        optimiser = PortfolioOptimiser(self.covariance_at(date, tickers), view_mode=self.view_mode)
        mcaps = self.market_caps_at(date, tickers)

        method = "max_sharpe"
        try:
            result = optimiser.optimise_black_litterman(tickers, views, mcaps=mcaps,
                                                        method=method, verbose=False)
        except Exception as error:
            # max_sharpe has no solution when no posterior return is positive.
            # A long-only book still has to hold something, so hold the least risky one.
            method = "min_volatility"
            print(f"[!] {date.date()}: max_sharpe failed ({error}); using {method}.")
            result = optimiser.optimise_black_litterman(tickers, views, mcaps=mcaps,
                                                        method=method, verbose=False)
        return result["weights"], forecasts, method

    def run(self, dates):
        """Weights and forecasts for each date, as Rebalance Date x ticker frames, plus the objective used."""
        weights, forecasts, methods = {}, {}, {}
        for date in dates:
            weights[date], forecasts[date], methods[date] = self.weights_at(date)
            held = sum(1 for w in weights[date].values() if w > 0.001)
            print(f"[ok] {date.date()}: {len(forecasts[date])} forecasts, {held} holdings")
        return pd.DataFrame(weights).T.fillna(0.0), pd.DataFrame(forecasts).T, methods


def run_backtest(run_name=None, max_tickers=None, out_dir=None):
    run_dir = PROJECT_ROOT / "runs" / (run_name or config.run_name())
    price_path = price_file()
    prices = pd.read_csv(price_path, parse_dates=["Date"])

    start, end, info = backtest_window(run_dir, prices)
    print(f"[i] Run {info['run']} trained through {info['data_cutoff']} ({info['cutoff_source']})")
    print(f"[i] Backtest window {info['test_start']} to {info['test_end']} "
          f"({info['n_test_days']} trading days)")

    tickers = None
    if max_tickers is not None:
        if out_dir is None:
            raise ValueError("A partial-universe backtest needs an explicit out_dir.")
        trained = pd.read_csv(run_dir / "results.csv")["ticker"]
        tickers = sorted(trained)[:max_tickers]

    backtester = BlackLittermanBacktester(run_dir, prices, shares=shares_source.load(), tickers=tickers)
    dates = rebalance_dates(prices["Date"], start, end, every=backtester.horizon)
    print(f"[i] {len(dates)} rebalance dates, every {backtester.horizon} trading days")

    weights, forecasts, methods = backtester.run(dates)

    out_dir = Path(out_dir) if out_dir else run_dir / "backtests" / f"{info['test_start']}_to_{info['test_end']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights.to_csv(out_dir / "weights_history.csv")
    forecasts.to_csv(out_dir / "forecasts_history.csv")

    no_shares = sorted(set(backtester.tickers) - set(backtester.shares.index))
    info.update({
        "price_file": price_path.name,
        "n_models": len(backtester.tickers),
        "rebalance_every_trading_days": backtester.horizon,
        "n_rebalances": len(dates),
        "covariance": f"Ledoit-Wolf, {COV_LOOKBACK}-day lookback, scaled to {backtester.horizon} days",
        "view_mode": backtester.view_mode,
        "fallback_market_cap": FALLBACK_MCAP,
        "tickers_on_fallback_market_cap": no_shares,
        "min_volatility_dates": [str(d.date()) for d, m in methods.items() if m != "max_sharpe"],
    })
    (out_dir / "backtest_info.json").write_text(json.dumps(info, indent=2))

    # A sibling folder, so rebuild_backtest measures the control like any other backtest.
    control_dir = out_dir.with_name(out_dir.name + "_top_decile")
    control_dir.mkdir(parents=True, exist_ok=True)
    top_fraction_weights(forecasts).to_csv(control_dir / "weights_history.csv")
    control_info = {**info, "strategy": f"equal weight on the top {CONTROL_FRACTION:.0%} of forecasts"}
    (control_dir / "backtest_info.json").write_text(json.dumps(control_info, indent=2))

    if no_shares:
        print(f"[!] {len(no_shares)} tickers have no shares outstanding on file and "
              f"were given a ${FALLBACK_MCAP:,.0f} market cap.")
    print(f"[ok] Written to {out_dir} and {control_dir.name}")
    print("[i] For performance: python -m trader.analysis.rebuild_backtest")
    return weights, forecasts, info


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", help="run directory name under runs/ (default: the one config.py names)")
    args = parser.parse_args()
    run_backtest(args.run)


if __name__ == "__main__":
    main()
