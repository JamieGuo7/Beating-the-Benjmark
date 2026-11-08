"""
Snapshot of the ESGU fund's current holdings, from iShares.

The ticker list in esgu_tickers.txt is an undated snapshot, and ESGU's index is
re-optimised often: on 2026-10-15 only 200 of its 275 tickers were still held.
iShares serves only the *current* holdings - the asOfDate parameter is ignored -
so membership history exists only if we keep a dated copy every time. That is
all this does: save the file as served, named by its own as-of date, and never
overwrite one already on disk.

The file also carries GICS sectors (trial 01: useful for neutralisation, not as
a signal) and index weights.

The first 9 lines are fund metadata; `read` skips them and normalises tickers
to Yahoo's convention (BRK B -> BRK-B). `universe` is every ticker ever seen: the
old list plus every snapshot, so a stock that leaves the index stays collected.

    python -m trader.data.sources.holdings
"""

import re
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from trader.data.sources import trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_DIR = project_root / "data" / "raw" / "index"
TICKER_PATH = OUT_DIR / "esgu_tickers.txt"

URL = ("https://www.ishares.com/us/products/286007/ishares-esg-aware-msci-usa-etf/"
       "latest-holdings.csv")
METADATA_LINES = 9

# Companies that changed ticker. Yahoo serves their full history under the new
# one and nothing under the old.
RENAMES = {"BK": "BNY", "MMC": "MRSH"}


def as_of_date(text):
    """The 'Fund Holdings as of' date in the metadata header, as YYYY-MM-DD."""
    match = re.search(r'Fund Holdings as of,"([^"]+)"', text)
    if not match:
        raise ValueError("No as-of date in the holdings header - has the file format changed?")
    return datetime.strptime(match.group(1), "%b %d, %Y").strftime("%Y-%m-%d")


def read(path):
    """A saved snapshot as a DataFrame of equity holdings only."""
    df = pd.read_csv(path, skiprows=METADATA_LINES)
    df = df[df["Asset Class"] == "Equity"].copy()
    df["Ticker"] = df["Ticker"].str.replace(" ", "-", regex=False).replace(RENAMES)
    return df


def universe(out_dir=OUT_DIR, ticker_path=TICKER_PATH):
    """Every ticker in the old list or any saved snapshot, under its current name."""
    tickers = {RENAMES.get(t, t) for t in ticker_path.read_text().split()}
    for path in sorted(out_dir.glob("esgu_holdings_*.csv")):
        tickers |= set(read(path)["Ticker"])
    return sorted(tickers)


def snapshot(out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    if not r.text.startswith("iShares"):
        raise ValueError("iShares returned something other than the holdings CSV")
    path = out_dir / f"esgu_holdings_{as_of_date(r.text)}.csv"
    if path.exists():
        print(f"{path.name} already saved")
        return path
    path.write_text(r.text, encoding="utf-8")
    print(f"saved {path.name}: {len(read(path))} equity holdings")
    return path


if __name__ == "__main__":
    trust_local_ca()
    snapshot()
