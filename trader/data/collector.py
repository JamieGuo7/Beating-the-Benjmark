"""
Downloads everything under data/raw/ in one go.

    python -m trader.data.collector
    python -m trader.data.collector --skip-earnings

- Holdings run first, because they decide which tickers to download.
- If one step fails, the rest still run. A summary at the end shows what worked.
- Prices are downloaded fresh into a new dated file each time, never added to
  the old one. Yahoo adjusts old prices whenever a dividend is paid, so mixing
  two downloads would give inconsistent prices.
- Old price files are never changed, so you can always rerun on the exact data
  a model was trained on.
- Yahoo drops companies once they're delisted. Any ticker missing from today's
  download is copied over from the previous file, so we don't lose its history.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from trader import config
from trader.data.sources import benchmark, earnings, holdings, regime, trust_local_ca

project_root = Path(__file__).resolve().parents[2]
PRICE_DIR = project_root / "data" / "raw" / "prices"
LEGACY_PRICE_NAME = "esgu_ohlcv_daily.csv"

# A fixed date, so every price file starts on the same day.
START = "2014-01-01"

# If more than 5% of tickers come back empty, the download probably failed.
MAX_MISSING = 0.05

# Tickers with fewer days than this are dropped (too short to use).
MIN_BARS = 30

COLUMNS = ['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume']


def price_file(vintage = None, price_dir = PRICE_DIR):
    """
    Which price file to read. Uses the date you pass in, then
    config.PRICE_VINTAGE, then the newest file.
    """
    vintage = vintage or config.PRICE_VINTAGE
    if vintage:
        path = price_dir / f"esgu_ohlcv_{vintage}.csv"
        if not path.exists():
            raise FileNotFoundError(f"No price vintage {vintage} at {path}")
        return path

    dated = sorted(price_dir.glob("esgu_ohlcv_????-??-??.csv"))
    return dated[-1] if dated else price_dir / LEGACY_PRICE_NAME


class DataCollector:
    """ Downloads prices from Yahoo and cleans them up. """

    def __init__(self, tickers, start = START, interval = '1d'):
        self.tickers = tickers
        self.start = start
        self.interval = interval

    def fetch(self, tickers):
        """ Downloads from Yahoo, up to yesterday (today isn't finished yet). """
        print(f"Downloading data for {len(tickers)} tickers...")
        return yf.download(
                    tickers,
                    start = self.start,
                    end = date.today().isoformat(),
                    interval = self.interval,
                    group_by = 'column',
                    auto_adjust=True)

    def tidy(self, df):
        """ Turns Yahoo's format into one row per ticker per day, dropping empty rows and short tickers. """
        if df.empty:
            raise ValueError("No raw data.")

        tidy_data = df.stack(level=1, future_stack=True).reset_index()
        tidy_data.rename(columns={'level_1': 'Ticker'}, inplace=True)
        tidy_data = tidy_data.dropna(subset = ['Close'])
        bars = tidy_data.groupby('Ticker')['Close'].transform('size')
        return tidy_data.loc[bars >= MIN_BARS, COLUMNS]

    def collect(self):
        """ Downloads and cleans everything, retrying empty tickers once. Returns the prices and anything still missing. """
        clean_data = self.tidy(self.fetch(self.tickers))
        missing = sorted(set(self.tickers) - set(clean_data['Ticker']))

        if missing:
            retried = self.fetch(missing)
            if not retried.empty:
                retried = self.tidy(retried)
                clean_data = pd.concat([clean_data, retried], ignore_index = True)
                missing = sorted(set(missing) - set(retried['Ticker']))

        return clean_data, missing


def carry_forward(clean_data, source):
    """ Copies over tickers from the old file that today's download is missing (skipping renamed ones). """
    if not source.exists():
        return clean_data, []

    rows = pd.read_csv(source, usecols = COLUMNS, parse_dates = ['Date'])
    gone = set(rows['Ticker']) - set(clean_data['Ticker']) - set(holdings.RENAMES)
    rows = rows[rows['Ticker'].isin(gone)].dropna(subset = ['Close'])
    rows = rows.drop_duplicates(subset = ['Date', 'Ticker'])
    return pd.concat([clean_data, rows[COLUMNS]], ignore_index = True), sorted(gone)


def collect_prices(tickers = None, price_dir = PRICE_DIR):
    """ Saves today's price file. If one already exists for today, it's kept. """
    path = price_dir / f"esgu_ohlcv_{date.today().isoformat()}.csv"
    if path.exists():
        return f"{path.name} already saved"

    tickers = tickers or holdings.universe()
    clean_data, missing = DataCollector(tickers).collect()
    if len(missing) > MAX_MISSING * len(tickers):
        raise ValueError(f"{len(missing)} of {len(tickers)} tickers came back empty, nothing saved")

    clean_data, carried = carry_forward(clean_data, price_file(price_dir = price_dir))
    missing = sorted(set(missing) - set(carried))

    # Save to a temp file first, so a crash mid-save can't leave a broken file behind.
    partial = path.with_suffix(".partial")
    clean_data.to_csv(partial, index = False)
    partial.replace(path)
    return (f"{path.name}: {clean_data['Ticker'].nunique()} tickers, "
            f"last bar {clean_data['Date'].max().date()}, carried forward: {carried}, no data for: {missing}")


def collect(skip_earnings = False):
    """ Runs every step in order. Returns the names of any that failed. """
    trust_local_ca()

    steps = [
        ("holdings", lambda: holdings.snapshot().name),
        ("prices", collect_prices),
        ("benchmark", benchmark.update),
        ("regime", regime.update),
    ]
    if not skip_earnings:
        steps.append(("earnings", earnings.update))

    outcomes = {}
    failed = []
    for name, step in steps:
        print(f"\n=== {name} ===")
        try:
            outcomes[name] = f"ok      {step() or ''}"
        except Exception as e:
            outcomes[name] = f"FAILED  {e}"
            failed.append(name)

    print("\n=== summary ===")
    for name, outcome in outcomes.items():
        print(f"{name:<10}{outcome}")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Refresh everything under data/raw/.")
    parser.add_argument("--skip-earnings", action = "store_true",
                        help = "skip the earnings step, which scrapes one ticker at a time")
    args = parser.parse_args()

    sys.exit(1 if collect(skip_earnings = args.skip_earnings) else 0)
