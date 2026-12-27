"""
Scoring for the v3 designs. 

We try to answer these questions via these metrics:

    ic_by_date     does the model rank stocks in the right order?
    newey_west_t   or was that luck?
    decile_book    would it make money after fees?
    versus         is it better than ridge?
    holm           or did we just try too many designs?

Scores and outcomes are [date, ticker] arrays over the test dates, NaN where
there is no stock.
"""

import numpy as np
import pandas as pd

from trader.utils.distributions import normal_cdf
from trader.v3 import spec


def _rank(a):
    return pd.Series(a).rank().to_numpy()


def ic_by_date(scores: np.ndarray, outcome: np.ndarray, min_stocks=spec.MIN_STOCKS) -> np.ndarray:
    """
    How well the model's ranking matched what happened, on each date.

    1 is a perfect ranking, 0 is guessing. Dates with too few stocks are NaN.
    Why ranks: one stock jumping 80% can't dominate the score.
    """
    out = np.full(len(scores), np.nan)
    for d, (s, o) in enumerate(zip(scores, outcome)):
        ok = ~np.isnan(s) & ~np.isnan(o)
        if ok.sum() >= min_stocks:
            out[d] = np.corrcoef(_rank(s[ok]), _rank(o[ok]))[0, 1]
    return out


def newey_west_t(x, lags=None) -> float:
    """
    Is the average of x really above or below zero, or is it luck?

    Why: a good average means little if it swings a lot between dates. Above 2
    is the usual bar. 
    
    Allows for nearby dates being related, like
    newey_west_sharpe_tstat in trader/evaluation/significance.py.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float('nan')
    lags = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else float('nan')


def p_above_zero(t: float) -> float:
    """Chance of a t-stat this high or higher if the true average were zero."""
    return float('nan') if np.isnan(t) else 1.0 - normal_cdf(t)


def holm(pvalues: dict) -> dict:
    """
    Makes p-values stricter when several designs are tested at once.

    Why: test 5 useless designs at 5% each and there is about a 23% chance that
    at least one looks good. Holm multiplies the smallest p-value by 5, the next
    by 4, and so on (never above 1, and never below the one before).
    """
    names = sorted(pvalues, key=pvalues.get)
    m, running, out = len(names), 0.0, {}
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def _decile_weights(s, decile):
    """Equal weights on the top and bottom `decile` of one date's scores."""
    ok = ~np.isnan(s)
    top, bot = np.zeros_like(s), np.zeros_like(s)
    if ok.sum() == 0:
        return top, bot
    pct = np.full_like(s, np.nan)
    pct[ok] = (_rank(s[ok]) - 0.5) / ok.sum()
    top[ok & (pct >= 1 - decile)] = 1.0
    bot[ok & (pct < decile)] = 1.0
    return top / max(top.sum(), 1), bot / max(bot.sum(), 1)


def decile_book(scores, outcome, decile=spec.DECILE, fee_bps=spec.FEE_BPS) -> pd.DataFrame:
    """
    Buy the top 10% of scores, bet against the bottom 10%: the return per date
    before fees (gross), after fees (net), and how much was traded (turnover).

    Why: a ranking can score well and still lose money, by only sorting the
    middle or by trading so much that fees eat the profit.

    Turnover is for one side, and ignores weights drifting with prices. Fees are
    paid on both sides, and the first date pays to build them. The cost of
    borrowing stocks to bet against is left out, so net is a bit generous.
    """
    rows, prev_top, prev_bot = [], None, None
    for s, o in zip(scores, outcome):
        top, bot = _decile_weights(s, decile)
        o0 = np.nan_to_num(o)
        gross = float(top @ o0 - bot @ o0)
        t_top = float(np.abs(top - (prev_top if prev_top is not None else 0)).sum())
        t_bot = float(np.abs(bot - (prev_bot if prev_bot is not None else 0)).sum())
        rows.append({'gross': gross, 'turnover': t_top,
                     'net': gross - (t_top + t_bot) * fee_bps / 10_000})
        prev_top, prev_bot = top, bot
    return pd.DataFrame(rows)


def summarise(dates, ic, book) -> dict:
    """
    One design's results in one row.

    Why IC by year: an average can hide a bad year (ridge was negative in 2022).
    """
    ic = pd.Series(ic, index=pd.DatetimeIndex(dates))
    by_year = ic.groupby(ic.index.year).mean()
    return {
        'mean_ic': float(ic.mean()),
        'nw_t': newey_west_t(ic.values),
        'pct_positive': float((ic.dropna() > 0).mean()),
        'ic_sd': float(ic.std()),
        'n_dates': int(ic.notna().sum()),
        'net_spread': float(book['net'].mean()),
        'gross_spread': float(book['gross'].mean()),
        'turnover': float(book['turnover'].iloc[1:].mean()),
        'ic_by_year': {int(y): float(v) for y, v in by_year.items()},
    }


def versus(ic: pd.Series, ridge_ic: pd.Series) -> dict:
    """
    Is a design better than ridge? Average IC gain, its t-stat and p-value.

    Why compare date by date: some months are hard for every model, and pairing
    them up cancels that out.
    """
    gain = (ic - ridge_ic).dropna()
    t = newey_west_t(gain.values)
    return {'gain': float(gain.mean()), 'gain_t': t, 'p': p_above_zero(t), 'n': int(len(gain))}
