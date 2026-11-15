import time
from pathlib import Path

import pandas as pd


class BatchTrainer:
    """Runs a TickerModelTrainer over every ticker, skipping the ones that fail."""

    def __init__(self, ticker_trainer, results_dir, fail_fast_after=5):
        self.ticker_trainer = ticker_trainer
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.fail_fast_after = fail_fast_after

        self.results_df = None
        self.failures = []
        self.total_time = 0

    def train_all(self, data, tickers):
        results = []
        start = time.time()
        by_ticker = dict(tuple(data.groupby('Ticker')))

        for i, ticker in enumerate(tickers, 1):
            print(f"\n{'#' * 70}\nProgress: {i}/{len(tickers)} | "
                  f"Elapsed: {(time.time() - start) / 60:.1f}m\n{'#' * 70}")
            try:
                results.append(self.ticker_trainer.train(ticker, by_ticker[ticker].copy()))
            except Exception as e:
                print(f"[X] Error training {ticker}: {e}")
                self.failures.append({'ticker': ticker, 'error': f"{type(e).__name__}: {e}"})

                # If the first few all fail, the fault is systematic (bad
                # feature name, encoding error...) - stop rather than burn hours.
                if not results and len(self.failures) >= self.fail_fast_after:
                    print(f"\n[X] Aborting: the first {len(self.failures)} tickers all failed.")
                    for f in self.failures[:3]:
                        print(f"      {f['ticker']}: {f['error']}")
                    return None

        self.total_time = (time.time() - start) / 60

        if self.failures:
            print(f"\n[!] {len(self.failures)} of {len(tickers)} tickers failed and were skipped.")
            pd.DataFrame(self.failures).to_csv(self.results_dir / "failures.csv", index=False)
        if not results:
            print("[X] No tickers successfully trained!")
            return None

        self.results_df = pd.DataFrame(results).sort_values('test_dir_acc', ascending=False)
        return self.results_df

    def save_results(self, filename='results.csv'):
        path = self.results_dir / filename
        self.results_df.to_csv(path, index=False)
        print(f"[*] Results saved to {path}")

    def save_forecasts(self, filename='forecasts.csv'):
        cols = ['ticker', 'target_date', 'forecast_return', 'test_dir_acc', 'test_r2']
        path = self.results_dir / filename
        self.results_df[cols].dropna(subset=['forecast_return']).to_csv(path, index=False)
        print(f"[*] Forecasts saved to {path}")

    def print_summary(self):
        df = self.results_df
        print(f"\n{'=' * 70}\nFINAL SUMMARY\n{'=' * 70}")
        print(f"Trained {len(df)} tickers in {self.total_time:.1f} min "
              f"({self.total_time / len(df):.1f} min each)")
        print(f"\nTest set:")
        print(f"   Direction accuracy - mean {df['test_dir_acc'].mean():.2f}%, "
              f"median {df['test_dir_acc'].median():.2f}%")
        print(f"   R2 - mean {df['test_r2'].mean():.4f}, median {df['test_r2'].median():.4f}")

        print(f"\nTop 10 by test direction accuracy:")
        cols = ['ticker', 'test_dir_acc', 'test_r2', 'test_rmse', 'epochs_trained', 'forecast_return']
        print(df[cols].head(10).to_string(index=False))
