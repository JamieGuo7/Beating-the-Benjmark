"""
Market-regime series: VIX and its term structure, rates, credit, and NFCI.

Promoted from trial 02, where VIX and NFCI worked as a gate on the beta/vol
tilt - the tilt's IC is ~0.08 when either is above its expanding median and ~0
below. Not as features: no regime series ranks stocks.

Every series is refetched whole on each run. They are small, and HYG/LQD are
dividend-adjusted, so their history shifts with every payout - appending would
splice two adjustments together.

Point-in-time: Yahoo closes are known at the close. NFCI is dated the Friday a
week ends but published the following Wednesday, so consumers must lag it at
least 5 business days. It is also revised slightly week to week and FRED serves
only the latest vintage - a small, known lookahead.

    python -m trader.data.sources.regime
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

from trader.data.sources import trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_DIR = project_root / "data" / "raw" / "regime"

YAHOO_SYMBOLS = ["^VIX", "^VIX3M", "^TNX", "^IRX", "HYG", "LQD"]
FRED_SERIES = ["NFCI"]
START = "2013-01-01"


def fetch_yahoo(start=START):
    """Daily closes, one column per symbol with the caret dropped (^VIX -> VIX)."""
    closes = yf.download(YAHOO_SYMBOLS, start=start, auto_adjust=True, progress=False)["Close"]
    if closes.empty:
        raise ValueError("Yahoo returned no regime data")
    closes.columns = [c.lstrip("^") for c in closes.columns]
    closes.index.name = "Date"
    return closes


def fetch_fred(series):
    """One FRED series as Date, value - the latest vintage only."""
    df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
    df.columns = ["Date", series]
    return df


def update(out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)

    closes = fetch_yahoo()
    closes.to_csv(out_dir / "yahoo_regime.csv")
    print(f"yahoo: {closes.shape}, {closes.index.min().date()} to {closes.index.max().date()}")

    for series in FRED_SERIES:
        df = fetch_fred(series)
        df.to_csv(out_dir / f"fred_{series.lower()}.csv", index=False)
        print(f"fred {series}: {len(df)} rows, last {df.Date.iloc[-1]}")


if __name__ == "__main__":
    trust_local_ca()
    update()
