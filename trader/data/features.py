"""

`engineer_features` is per-ticker.
`engineer_panel` is the entry point, it runs the per-ticker stage for each ticker
And then adds the relative features beta, the cross-sectional ranks, and
the market-residual target.
"""

import numpy as np
import pandas as pd
import ta

from trader.config import (
    FORECAST_HORIZON_DAYS,
    FEATURE_COLS,
    CROSS_SECTIONAL_RANK,
    TARGET_MODE,
    MIN_CROSS_SECTION,
)
from trader.data.sources import earnings


TOTAL_TARGET_COL = f"{FORECAST_HORIZON_DAYS} Day Forward Return"
RESIDUAL_TARGET_COL = f"{FORECAST_HORIZON_DAYS} Day Forward Residual Return"

PANEL_FEATURE_COLS = ['beta_252', 'ear_2d']

# How long after a release its announcement return still counts as news in calendar days
FRESH_DAYS = 31

# Ranking overwrites each feature with its percentile among that day's tickers
# (e.g. beta 1.8 -> +0.5). The original value is copied to "{col}_raw" first,
# purely so the panel can still be inspected. 
# Models only train on FEATURE_COLS.
RAW_SUFFIX = '_raw'


def engineer_features(df):
    """
    Technical indicators for a single ticker, in date order.
    """
    df = df.copy()

    close, high, low, volume = df['Close'], df['High'], df['Low'], df['Volume']
    log_ret = np.log(close / close.shift(1))
    df['log_ret'] = log_ret

    # Volatility
    df['ATR'] = ta.volatility.average_true_range(high, low, close)
    df['NATR'] = (df['ATR'] / close) * 100

    df['realised_vol'] = log_ret.rolling(63).std()

    df['max_ret_21d'] = log_ret.rolling(21).max()

    df['sma_200'] = close.rolling(window=200).mean()
    df['dist_sma200'] = (close / df['sma_200']) - 1

    # Momentum.
    df['ret_5d'] = np.log(close / close.shift(5))
    df['ret_21d'] = np.log(close / close.shift(21))
    df['momentum_quality'] = (close - close.shift(21)) / df['ATR']

    # Breakout Signal
    df['high_52w'] = close.rolling(window=252).max()
    df['dist_high52w'] = (close / df['high_52w']) - 1

    # Efficiency Ratio
    df['efficiency_ratio'] = (
            (close - close.shift(20)).abs() /
            (close.diff().abs().rolling(20).sum())
    )

    # ADX Slope
    df['ADX'] = ta.trend.adx(high, low, close)
    df['adx_slope'] = df['ADX'].diff(5)

    # Volume and liquidity.
    dollar_volume = (close * volume).replace(0, np.nan)
    df['vol_ratio'] = volume / volume.rolling(20).mean()
    df['dollar_vol'] = np.log(dollar_volume)

    # Amihud illiquidity: price impact per dollar traded, scaled by 1e9.
    df['amihud'] = (log_ret.abs() / dollar_volume).rolling(21).mean() * 1e9

    # Forward Return Target. Always the total log return
    df[TOTAL_TARGET_COL] = np.log(
        close.shift(-FORECAST_HORIZON_DAYS) / close
    )

    return df


def _rolling_beta(close_log_ret, mkt_ret, window=252):
    cov = close_log_ret.rolling(window).cov(mkt_ret)
    var = mkt_ret.rolling(window).var()
    return cov / var


def _announcement_return(panel, announcements):
    bars = panel[['Date', 'Ticker']].copy()
    excess = panel['log_ret'] - panel['mkt_ret']
    bars['ear_2d'] = excess.groupby(panel['Ticker']).transform(lambda s: s.rolling(2).sum())
    bars = bars.sort_values('Date')

    releases = pd.merge_asof(
        announcements.assign(usable=announcements['ann_date'] + pd.Timedelta(days=1)).sort_values('usable'),
        bars, left_on='usable', right_on='Date', by='Ticker', direction='forward',
    ).dropna(subset=['Date']).rename(columns={'Date': 'release_day'})

    carried = pd.merge_asof(
        bars[['Date', 'Ticker']], releases[['Ticker', 'release_day', 'ear_2d']].sort_values('release_day'),
        left_on='Date', right_on='release_day', by='Ticker', direction='backward',
    )
    age = (carried['Date'] - carried['release_day']).dt.days
    carried['ear_2d'] = carried['ear_2d'].where(age <= FRESH_DAYS)
    return panel.merge(carried[['Date', 'Ticker', 'ear_2d']], on=['Date', 'Ticker'], how='left')


def engineer_panel(panel, feature_cols=None, rank=None, target_mode=None, announcements=None):
    """
    Engineer features for a long-format panel of many tickers.

    Expects columns Date, Ticker and OHLCV. Returns the same rows sorted by
    (Ticker, Date), carrying every feature column plus both targets.
    """
    feature_cols = list(FEATURE_COLS if feature_cols is None else feature_cols)
    rank = CROSS_SECTIONAL_RANK if rank is None else rank
    target_mode = TARGET_MODE if target_mode is None else target_mode

    if target_mode not in ('total', 'residual'):
        raise ValueError(
            f"target_mode must be 'total' or 'residual', got {target_mode!r}"
        )

    missing = {'Date', 'Ticker'} - set(panel.columns)
    if missing:
        raise ValueError(
            f"engineer_panel needs a long-format frame with {sorted(missing)} "
            f"as columns. Got: {list(panel.columns)}"
        )

    panel = panel.copy()
    panel['Date'] = pd.to_datetime(panel['Date'])

    # per ticker features
    frames = []
    for ticker, group in panel.groupby('Ticker', sort=True):
        frames.append(engineer_features(group.sort_values('Date')))
    panel = pd.concat(frames, ignore_index=True)

    # market return and beta
    panel['mkt_ret'] = panel.groupby('Date')['log_ret'].transform('mean')

    panel = panel.sort_values(['Ticker', 'Date'])
    panel['beta_252'] = (
        panel.groupby('Ticker', group_keys=False)
             .apply(lambda g: _rolling_beta(g['log_ret'], g['mkt_ret']),
                    include_groups=False)
    )

    if 'ear_2d' in feature_cols:
        if announcements is None:
            announcements = earnings.load()
        panel = _announcement_return(panel, announcements)

    # targets
    counts = panel.groupby('Date')['Ticker'].transform('size')
    mkt_fwd = panel.groupby('Date')[TOTAL_TARGET_COL].transform('mean')
    panel[RESIDUAL_TARGET_COL] = (
        panel[TOTAL_TARGET_COL] - mkt_fwd.where(counts >= MIN_CROSS_SECTION)
    )

    # cross-sectional ranking
    if rank:
        thin = counts < MIN_CROSS_SECTION
        for col in feature_cols:
            if col not in panel.columns:
                raise KeyError(
                    f"'{col}' is in FEATURE_COLS but no stage produces it. "
                    f"Produced: {sorted(set(panel.columns))}"
                )
                
            # Keep the pre-rank value so the panel can still be checked. e.g. Ranked
            # beta of -0.22 only means "bottom third", not an actual beta.
            panel[f"{col}{RAW_SUFFIX}"] = panel[col]

            # Percentile within the day, centred so the median stock is 0.
            ranked = panel.groupby('Date')[col].rank(pct=True) - 0.5

            # No fresh release means no news: treat it as average (0) rather
            # than drop the row, which would lose two thirds of the panel.
            if col == 'ear_2d':
                ranked = ranked.fillna(0)

            # Too few tickers on a date to rank meaningfully; blank it out.
            panel[col] = ranked.mask(thin)
            
    return panel.reset_index(drop=True)
