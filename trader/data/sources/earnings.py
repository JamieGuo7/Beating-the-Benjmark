"""
Earnings announcement history per ticker: date, consensus EPS, reported EPS, surprise.

Promoted from trial 03. The signal that survived is the 2-day announcement
return (`ear_2d`, IC t 2.6 on fresh releases), which needs only the dates from
here plus prices; the EPS surprise is kept alongside because it is free.

One CSV per ticker in data/raw/earnings/. A refresh merges what Yahoo returns
with what is already on disk, so a release that drops out of Yahoo's window is
never lost; on a clash the new row wins. Yahoo repeats a few timestamps
among its oldest rows (no EPS, ~65 across the universe); only one is kept. Rows with no Reported EPS are
*scheduled* releases, not reported ones - consumers must drop them.

Point-in-time: `earnings_ts` is the announcement timestamp in UTC. A release is
usable from the first trading day after its New York calendar date - exact for
after-close releases, one day conservative for pre-open ones.

Slow - one scrape per ticker.

    python -m trader.data.sources.earnings
"""

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from trader.data.sources import holdings, trust_local_ca

project_root = Path(__file__).resolve().parents[3]
OUT_DIR = project_root / "data" / "raw" / "earnings"


def fetch(ticker):
    df = yf.Ticker(ticker).get_earnings_dates(limit=100)
    if df is None or df.empty:
        raise ValueError("empty")
    df = df.reset_index().rename(columns={"Earnings Date": "earnings_ts"})
    df["earnings_ts"] = pd.to_datetime(df["earnings_ts"], utc=True)
    return df


def merge(old, new):
    """Union of both, keyed on the announcement timestamp, the new row winning."""
    old["earnings_ts"] = pd.to_datetime(old["earnings_ts"], utc=True)
    out = pd.concat([old, new]).drop_duplicates("earnings_ts", keep="last")
    return out.sort_values("earnings_ts", ascending=False)


def load(in_dir=OUT_DIR):
    """Reported releases as Ticker, ann_date (New York calendar date), scheduled ones dropped."""
    frames = [pd.read_csv(path).assign(Ticker=path.stem) for path in sorted(in_dir.glob("*.csv"))]
    events = pd.concat(frames, ignore_index=True).dropna(subset=["Reported EPS"])
    stamps = pd.to_datetime(events["earnings_ts"], utc=True, format="ISO8601")
    events["ann_date"] = stamps.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return events[["Ticker", "ann_date"]].drop_duplicates()


def update(tickers=None, out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    tickers = tickers or holdings.universe()
    failed = []
    for i, ticker in enumerate(tickers):
        path = out_dir / f"{ticker}.csv"
        try:
            df = fetch(ticker)
        except Exception as e:
            failed.append(ticker)
            print(f"{ticker}: {e}")
            continue
        if path.exists():
            df = merge(pd.read_csv(path), df)
        df.to_csv(path, index=False)
        print(f"[{i + 1}/{len(tickers)}] {ticker}: {len(df)} rows")
        time.sleep(0.5)
    if len(failed) == len(tickers):
        raise ValueError(f"all {len(tickers)} tickers failed")
    return f"{len(tickers) - len(failed)} tickers, failed: {failed}"


if __name__ == "__main__":
    trust_local_ca()
    print(update())
