import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from trader.config import FORECAST_HORIZON_DAYS
from trader.data.preprocessing import SequencePreprocessor
from trader.models.lstm import LSTMPredictor
from trader.models.callbacks import create_callbacks
from trader.evaluation.metrics import calculate_metrics
from trader.evaluation.plots import plot_predictions

SPLITS = ("train", "val", "test")


def calendar_split(panel, feature_cols, target_col, train_ratio, val_ratio):
    """
    The two dates every ticker in a run is split on: (val_start, test_start).

    Ratios are of the whole panel's trading days, so every ticker shares the
    same test period regardless of when it listed.
    """
    usable = panel.dropna(subset=list(feature_cols) + [target_col])
    dates = usable['Date'].drop_duplicates().sort_values()
    val_start = dates.iloc[int(len(dates) * train_ratio)]
    test_start = dates.iloc[int(len(dates) * (train_ratio + val_ratio))]
    return val_start, test_start


class TickerModelTrainer:
    """Trains, evaluates and forecasts with one LSTM per ticker."""

    def __init__(self, feature_cols, target_col, split_dates, models_dir=None, plots_dir=None,
                 window=30, horizon=FORECAST_HORIZON_DAYS,
                 epochs=100, batch_size=32, learning_rate=0.005):
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.split_dates = split_dates  # (val_start, test_start), from calendar_split
        self.models_dir = models_dir
        self.plots_dir = plots_dir
        self.window = window
        self.horizon = horizon  # must match the forward-return shift in engineer_features
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        self.preprocessor = None
        self.model = None

    def prepare_data(self, df_ticker):
        """
        Build sequences for one ticker from a frame `engineer_panel` produced.

        Returns X, y, the full frame (needed for the forecast, still has NaNs)
        and the truncated frame the sequences were built from.
        """
        df_full = (df_ticker.assign(Date=pd.to_datetime(df_ticker['Date']))
                            .set_index('Date').sort_index())

        missing = set(self.feature_cols + [self.target_col]) - set(df_full.columns)
        if missing:
            raise ValueError(f"Missing {sorted(missing)}; run the panel through engineer_panel first.")
        if len(df_full) < 500:
            raise ValueError(f"Insufficient data: {len(df_full)} rows")

        df_truncated = df_full.dropna(subset=self.feature_cols + [self.target_col])

        self.preprocessor = SequencePreprocessor(window=self.window)
        X, y = self.preprocessor.create_sequences(
            df_truncated[self.feature_cols].values, df_truncated[self.target_col].values
        )
        if len(X) < 100:
            raise ValueError(f"Too few sequences: {len(X)}")

        print(f"[*] {len(df_truncated)} rows -> {len(X)} sequences")
        return X, y, df_full, df_truncated

    def split_data(self, X, y, df_full, df_truncated):
        """
        Split sequences on the run's two dates.
        """
        val_start, test_start = self.split_dates

        first_bar = df_truncated.index[:len(X)]
        label_start = df_truncated.index[self.window:]
        last_bar = df_full.index[df_full.index.get_indexer(label_start) + self.horizon]

        masks = {
            "train": last_bar < val_start,
            "val": (first_bar >= val_start) & (last_bar < test_start),
            "test": first_bar >= test_start,
        }

        # Late listers have no train split, delisted tickers no test split.
        # Fail by name so BatchTrainer skips the ticker and says why.
        counts = {name: int(m.sum()) for name, m in masks.items()}
        if counts["train"] < 100 or counts["val"] < 20 or counts["test"] < 20:
            raise ValueError(
                f"Not enough history to split on {val_start.date()} and "
                f"{test_start.date()}: " + ", ".join(f"{k}={v}" for k, v in counts.items())
            )

        for name, m in masks.items():
            print(f"   {name:5}: {first_bar[m][0].date()} to {last_bar[m][-1].date()}  ({counts[name]} sequences)")

        return tuple((X[m], y[m]) for m in masks.values())

    def train(self, ticker, df_ticker):
        print(f"\n{'=' * 70}\n[>] Training model for: {ticker}\n{'=' * 70}")

        X, y, df_full, df_truncated = self.prepare_data(df_ticker)
        splits = dict(zip(SPLITS, self.split_data(X, y, df_full, df_truncated)))

        # Fit scaling/PCA on train only, then apply it to every split.
        scaled = {"train": self.preprocessor.fit_transform(*splits["train"])}
        for name in ("val", "test"):
            scaled[name] = self.preprocessor.transform(*splits[name])

        preprocessor_dir = Path(self.models_dir) / "preprocessors"
        preprocessor_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.preprocessor, preprocessor_dir / f"{ticker}_preprocessor.joblib")

        X_train = scaled["train"][0]
        self.model = LSTMPredictor((X_train.shape[1], X_train.shape[2]), self.learning_rate)

        print("[>] Training...", end='', flush=True)
        start = time.time()
        history = self.model.train(
            *scaled["train"], *scaled["val"],
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=create_callbacks(ticker, self.models_dir),
        )
        epochs_trained = len(history.history['loss'])
        print(f" done in {time.time() - start:.1f}s ({epochs_trained} epochs)")

        return self.evaluate_and_visualise(ticker, history, splits, scaled, df_full)

    def evaluate_and_visualise(self, ticker, history, splits, scaled, df_full):
        """Metrics and plots for each split, plus the forward forecast."""
        actual, predicted, results = {}, {}, {'ticker': ticker,
                                               'epochs_trained': len(history.history['loss'])}

        for name in SPLITS:
            actual[name] = splits[name][1]
            predicted[name] = self.preprocessor.inverse_transform_y(
                self.model.predict(scaled[name][0])
            )
            metrics = calculate_metrics(actual[name], predicted[name])
            print(f"   {name:5} - R2: {metrics['r2']:.4f}, Dir Acc: {metrics['direction_accuracy']:.2f}%")
            results[f'{name}_r2'] = metrics['r2']
            results[f'{name}_rmse'] = metrics['rmse']
            results[f'{name}_dir_acc'] = metrics['direction_accuracy']

        plot_predictions(
            ticker,
            actual["train"], predicted["train"],
            actual["val"], predicted["val"],
            actual["test"], predicted["test"],
            history,
            self.plots_dir,
        )

        forecast_pct, target_date = self.generate_forecast(df_full)
        print(f"   Forecast return: {forecast_pct:.2f}% for {target_date}")
        results['target_date'] = target_date
        results['forecast_return'] = forecast_pct
        return results

    def generate_forecast(self, df_full):
        """Predict the return `horizon` business days after the last bar."""
        df_inference = df_full.tail(self.window)
        if len(df_inference) < self.window:
            return None, None

        nan_count = df_inference[self.feature_cols].isna().sum().sum()
        if nan_count:
            print(f"   [!] {nan_count} NaN values in features!")

        X_seq = df_inference[self.feature_cols].values.reshape(1, self.window, len(self.feature_cols))
        forecast_log = self.preprocessor.inverse_transform_y(
            self.model.predict(self.preprocessor.transform(X_seq))
        )[0]

        forecast_pct = (np.exp(forecast_log) - 1) * 100
        target_date = df_inference.index[-1] + pd.offsets.BDay(self.horizon)
        return forecast_pct, target_date.date()
