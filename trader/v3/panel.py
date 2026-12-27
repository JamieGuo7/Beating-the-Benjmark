"""
The date x ticker panel for v3

    X      [date, ticker, feature]  each feature ranked within its date to [-1, 1],
                                    0 where missing (the median after ranking)
    y      [date, ticker]           the 21-day forward return, ranked within date
    resid  [date, ticker]           the 21-day forward residual log return, for spreads
    valid  [date, ticker]           the stock has every required feature that day,
                                    and the date has at least MIN_STOCKS such stocks
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.data.collector import price_file
from trader.data.features import engineer_panel, RESIDUAL_TARGET_COL, TOTAL_TARGET_COL
from trader.data.sources import sectors
from trader.v3 import spec


def rank_to_unit(values: pd.Series, dates: pd.Series) -> pd.Series:
    rank = values.groupby(dates).rank(method='average')
    count = values.groupby(dates).transform('count')
    unit = 2 * (rank - 1) / (count - 1).where(count > 1) - 1
    return unit.where(count > 1, 0.0).where(values.notna())


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: list
    X: np.ndarray
    y: np.ndarray
    resid: np.ndarray
    valid: np.ndarray
    sector: np.ndarray
    sector_names: list
    naive: dict = field(default_factory=dict)
    heldout: bool = False
    source: dict = field(default_factory=dict)

    @property
    def first_valid(self) -> int:
        """First date index with a full cross-section, i.e. after feature warm-up."""
        return int(np.argmax(self.valid.any(axis=1)))

    def flat(self, i: int) -> np.ndarray:
        """Features on date i: [ticker, feature]."""
        return self.X[i]

    def sequence(self, i: int, window: int = spec.WINDOW) -> np.ndarray:
        """The `window` days ending on date i: [ticker, day, feature]."""
        if i < window - 1:
            raise IndexError(f"date {i} has fewer than {window} days of history")
        return self.X[i - window + 1:i + 1].transpose(1, 0, 2)


def build_long(prices: pd.DataFrame, sector_map: dict, cutoff=spec.CUTOFF, heldout=False):
    """Long-format panel: ranked features, rank target, naive signals, lockbox applied."""
    long = engineer_panel(prices, feature_cols=spec.FEATURES, rank=False)
    long = long.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    by_ticker = long.groupby('Ticker')

    long['mom_12_1'] = np.log(by_ticker['Close'].shift(21) / by_ticker['Close'].shift(252))

    required = [f for f in spec.FEATURES if f not in spec.MAY_BE_MISSING]
    ok = long[required].notna().all(axis=1) & long['Ticker'].isin(sector_map)
    ok &= ok.groupby(long['Date']).transform('sum') >= spec.MIN_STOCKS
    long['valid'] = ok

    # Ranks are taken among the valid rows only, so a stock still warming up
    # cannot shift anyone else's rank.
    v = long[ok]
    for col in spec.FEATURES:
        long[col] = rank_to_unit(v[col], v['Date']).reindex(long.index).fillna(0.0)
    long['reversal'] = rank_to_unit(-v['ret_21d'], v['Date']).reindex(long.index)
    long['momentum'] = rank_to_unit(v['mom_12_1'], v['Date']).reindex(long.index)

    # Lockbox. The target window ends 21 rows later for this ticker; blank any
    # that ends after the cutoff, or that cannot be dated at all.
    target_end = by_ticker['Date'].shift(-spec.HORIZON)
    locked = target_end.isna() | (target_end > pd.Timestamp(cutoff))
    if not heldout:
        long.loc[locked, [TOTAL_TARGET_COL, RESIDUAL_TARGET_COL]] = np.nan
    long['target_end'] = target_end
    long['y'] = rank_to_unit(long[TOTAL_TARGET_COL].where(ok), long['Date'])
    return long


def to_dense(long: pd.DataFrame, sector_map: dict, heldout=False, source=None) -> Panel:
    dates = pd.DatetimeIndex(sorted(long['Date'].unique()))
    tickers = sorted(long['Ticker'].unique())
    di = dates.get_indexer(long['Date'])
    ti = pd.Index(tickers).get_indexer(long['Ticker'])
    D, N, F = len(dates), len(tickers), len(spec.FEATURES)

    def grid(values, fill=np.nan, dtype=np.float32):
        out = np.full((D, N), fill, dtype=dtype)
        out[di, ti] = values
        return out

    X = np.zeros((D, N, F), dtype=np.float32)
    X[di, ti] = long[spec.FEATURES].to_numpy(np.float32)
    valid = grid(long['valid'].to_numpy(), False, bool)
    X[~valid] = 0.0

    names = sorted({sector_map[t] for t in tickers if t in sector_map})
    sector = np.array([names.index(sector_map[t]) if t in sector_map else 0 for t in tickers])

    return Panel(
        dates=dates, tickers=tickers, X=X,
        y=np.where(valid, grid(long['y'].to_numpy()), np.nan),
        resid=np.where(valid, grid(long[RESIDUAL_TARGET_COL].to_numpy()), np.nan),
        valid=valid, sector=sector, sector_names=names,
        naive={k: np.where(valid, grid(long[k].to_numpy()), np.nan) for k in spec.NAIVE},
        heldout=heldout, source=source or {},
    )


def build(heldout=False, price_path=None) -> Panel:
    """The panel from the configured price file. heldout=True opens the lockbox."""
    path = price_path or price_file()
    prices = pd.read_csv(path, usecols=['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume'],
                         parse_dates=['Date'])
    sector_map = sectors.load()
    long = build_long(prices, sector_map, heldout=heldout)
    return to_dense(long, sector_map, heldout=heldout,
                    source={'price_file': path.name, 'n_sectors': len(set(sector_map.values()))})
