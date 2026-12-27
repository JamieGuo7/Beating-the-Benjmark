"""
Shares outstanding, for the market caps behind the Black-Litterman prior.

Yahoo serves only today's figure, so this is not history: each run saves a
dated file of the tickers no earlier file covers, and never touches an existing
one. A backtest applies these figures to earlier dates, which is an
approximation - share counts of large caps move slowly, but they do move.

    python -m trader.data.sources.shares
"""

from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from trader.data.sources import holdings, trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_DIR = project_root / "data" / "raw" / "fundamentals"


def load(out_dir=OUT_DIR):
    """Shares outstanding per ticker: the newest figure across every saved file."""
    files = sorted(Path(out_dir).glob("shares_outstanding*.csv"))
    if not files:
        return pd.Series(dtype=float, name="shares")
    shares = pd.concat(pd.read_csv(f, parse_dates=["date"]) for f in files)
    return shares.sort_values("date").groupby("ticker")["shares"].last()


def fetch(tickers):
    """Today's shares outstanding for each ticker Yahoo has a figure for."""
    found = {}
    for ticker in tickers:
        try:
            # Not fast_info["shares"]: that is the whole company, so a
            # two-class name like GOOG and GOOGL would be counted twice over.
            shares = yf.Ticker(ticker).info.get("sharesOutstanding")
        except Exception as error:
            print(f"[!] {ticker}: {error}")
            continue
        if shares and shares > 0:
            found[ticker] = int(shares)
        else:
            print(f"[!] {ticker}: no shares outstanding from Yahoo")
    return found


def update(out_dir=OUT_DIR, tickers=None):
    """Fetch the universe's tickers that no saved file covers, into a new dated file."""
    tickers = holdings.universe() if tickers is None else tickers
    missing = sorted(set(tickers) - set(load(out_dir).index))
    if not missing:
        return "nothing missing"

    found = fetch(missing)
    if not found:
        raise ValueError(f"Yahoo returned no shares outstanding for any of {len(missing)} tickers")

    today = date.today().isoformat()
    path = Path(out_dir) / f"shares_outstanding_{today}.csv"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; it is never overwritten")
    pd.DataFrame({"date": today, "ticker": list(found), "shares": list(found.values())}).to_csv(path, index=False)
    return f"{len(found)} of {len(missing)} missing tickers saved to {path.name}"


if __name__ == "__main__":
    trust_local_ca()
    print(update())
