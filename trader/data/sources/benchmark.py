"""
The ESGU fund's own price series, the benchmark every backtest is measured against.

Refetched whole on each run, like the regime series: it is dividend-adjusted, so
its history shifts with every payout and appending would splice two adjustments.

    python -m trader.data.sources.benchmark
"""

from pathlib import Path

import yfinance as yf

from trader.data.sources import trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_PATH = project_root / "data" / "raw" / "index" / "esgu_benchmark.csv"

SYMBOL = "ESGU"


def fetch():
    """Daily adjusted closes as Date, Close, Ticker."""
    closes = yf.download(SYMBOL, period="max", auto_adjust=True, progress=False)["Close"]
    if closes.empty:
        raise ValueError("Yahoo returned no benchmark data")
    return closes[SYMBOL].dropna().rename("Close").reset_index().assign(Ticker=SYMBOL)


def update(path=OUT_PATH):
    df = fetch()
    df.to_csv(path, index=False)
    return f"{len(df)} rows, last {df.Date.max().date()}"


if __name__ == "__main__":
    trust_local_ca()
    print(update())
