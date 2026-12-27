"""
GICS sector for every ticker, from the iShares holdings files.
Stocks that have left the fund use Yahoo's sector instead.

Each stock keeps today's sector for its whole history (slight look-ahead).
    python -m trader.data.sources.sectors
"""

from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from trader.data.sources import holdings, trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_DIR = project_root / "data" / "raw" / "fundamentals"

# Yahoo/Morningstar sector -> GICS sector as iShares labels it.
YAHOO_TO_GICS = {
    "Technology": "Information Technology",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials",
    "Communication Services": "Communication",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}

# Stocks where Yahoo's sector doesn't match GICS. Last checked 2026-12-11.
GICS_OVERRIDES = {
    "FIS": "Financials",
    "LDOS": "Industrials",
    "FTV": "Industrials",
    "BALL": "Materials",
    "CCK": "Materials",
    "POOL": "Consumer Discretionary",
}


def from_holdings():
    """Ticker -> GICS sector from every holdings snapshot, newest winning."""
    found = {}
    for path in sorted(holdings.OUT_DIR.glob("esgu_holdings_*.csv")):
        found.update(holdings.read(path).set_index("Ticker")["Sector"].dropna())
    return found


def load(out_dir=OUT_DIR):
    """Ticker -> GICS sector: holdings snapshots first, then saved Yahoo fills."""
    found = {}
    for path in sorted(Path(out_dir).glob("sectors_*.csv")):
        found.update(pd.read_csv(path).set_index("ticker")["sector"].dropna())
    found.update(from_holdings())
    return found


def fetch(tickers):
    """Rows of (ticker, GICS sector, Yahoo's own label) for tickers Yahoo knows."""
    rows = []
    for ticker in tickers:
        try:
            yahoo = yf.Ticker(ticker).info.get("sector")
        except Exception as error:
            print(f"[!] {ticker}: {error}")
            continue
        gics = GICS_OVERRIDES.get(ticker) or YAHOO_TO_GICS.get(yahoo)
        if gics is None:
            print(f"[!] {ticker}: no usable sector from Yahoo ({yahoo!r})")
            continue
        source = "override" if ticker in GICS_OVERRIDES else "yahoo"
        rows.append({"ticker": ticker, "sector": gics, "source": source, "yahoo_sector": yahoo})
    return rows


def update(out_dir=OUT_DIR, tickers=None):
    """Fill the universe's tickers that no snapshot or saved file covers."""
    tickers = holdings.universe() if tickers is None else tickers
    missing = sorted(set(tickers) - set(load(out_dir)))
    if not missing:
        return "nothing missing"

    rows = fetch(missing)
    if not rows:
        raise ValueError(f"Yahoo returned no sector for any of {len(missing)} tickers")

    today = date.today().isoformat()
    path = Path(out_dir) / f"sectors_{today}.csv"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; it is never overwritten")
    pd.DataFrame(rows).assign(date=today).to_csv(path, index=False)
    still = sorted(set(missing) - {r["ticker"] for r in rows})
    return f"{len(rows)} of {len(missing)} missing tickers saved to {path.name}; unknown: {still}"


if __name__ == "__main__":
    trust_local_ca()
    print(update())
