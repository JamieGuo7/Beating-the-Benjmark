"""
Tests the finalist (ridge) on the held-out year, once.

Run in order:
    python -m trader.v3.heldout score      # rank the stocks on each held-out date
    python -m trader.v3.heldout backtest   # turn those rankings into a portfolio

score:
- Train on everything up to a year before DATA_CUTOFF.
- Validate on the last year before it. That IC sets how bold the views are.
- Rank the stocks every 21st trading day of the year after it.
- Momentum and reversal are scored too, for comparison.

backtest:
- Rankings -> views -> Black-Litterman -> weights, compared with ESGU and
  equal weight.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trader.backtesting.backtest import COV_LOOKBACK, FALLBACK_MCAP
from trader.data.collector import price_file
from trader.data.sources import shares as shares_source
from trader.portfolio.covariance import CovarianceCalculator
from trader.v3 import metrics, models, spec
from trader.v3.panel import build
from trader.v3.run import MODELS_TRIED, RUNS_DIR, record_model, manifest
from trader.v3.views import grinold_kahn
from trader.v3.walkforward import heldout_fold

FINALIST = 'ridge'


def heldout_dir(name=FINALIST) -> Path:
    return RUNS_DIR / f"v3_{name}" / "heldout"


def score(name=FINALIST):
    out = heldout_dir(name)
    if out.exists():
        raise FileExistsError(f"{out} exists: the held-out year has already been scored.")

    print("[*] Building the panel (lockbox OPEN)...", flush=True)
    panel = build(heldout=True)
    fold = heldout_fold(panel.dates, panel.first_valid)
    print("   ", fold.describe(panel.dates), flush=True)

    t0 = time.time()
    design = models.make(name).fit(panel, fold)
    val_ic = float(np.nanmean(metrics.ic_by_date(design.predict(panel, fold.val),
                                                 panel.resid[fold.val])))
    dates, outcome = panel.dates[fold.test], panel.resid[fold.test]

    results, ic_by_date = {}, {}
    for label, scorer in [(name, design)] + [(n, models.make(n)) for n in spec.NAIVE]:
        scores = scorer.predict(panel, fold.test)
        ic = metrics.ic_by_date(scores, outcome)
        results[label] = metrics.summarise(dates, ic, metrics.decile_book(scores, outcome))
        ic_by_date[label] = {str(d.date()): (None if np.isnan(v) else float(v)) for d, v in zip(dates, ic)}
        if label == name:
            kept = scores

    out.mkdir(parents=True)
    long = pd.DataFrame(kept, index=dates, columns=panel.tickers).stack().rename('score')
    long.rename_axis(['date', 'ticker']).reset_index().to_csv(out / "predictions.csv.gz", index=False)
    (out / "metrics.json").write_text(json.dumps({
        'finalist': name, 'val_ic': val_ic, 'summary': results, 'ic_by_date': ic_by_date,
        'seconds': round(time.time() - t0, 1),
        'caveat': 'second look: this year was already seen by the v2 LSTM, ridge and GBRT',
    }, indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest(panel, [fold], name, design),
                                                  indent=2, default=str))
    total = record_model(name, suffix=' held-out refit')

    for label, s in results.items():
        print(f"[ok] {label:9}: IC {s['mean_ic']:+.4f} (NW t {s['nw_t']:+.2f}), "
              f"{s['pct_positive']:.0%} dates positive, net decile spread {s['net_spread']:+.4f}, "
              f"{s['n_dates']} dates")
    print(f"[i] {name} validation IC {val_ic:+.4f}; models tried so far: {total}")
    print(f"[i] Walk-forward {name} IC for comparison: "
          f"{json.loads((RUNS_DIR / f'v3_{name}' / 'metrics.json').read_text())['summary']['mean_ic']:+.4f}")


def residual_vol(closes, lookback=COV_LOOKBACK, horizon=spec.HORIZON):
    """Each stock's trailing residual volatility over the horizon.

    Residual means minus that day's equal-weighted mean log return; daily SD
    over `lookback` days, scaled by sqrt(horizon). Only bars up to the last row.
    """
    daily = np.log(closes.tail(lookback + 1)).diff().iloc[1:]
    resid = daily.sub(daily.mean(axis=1), axis=0)
    return resid.std() * np.sqrt(horizon)


def weights_on(date, scores, closes, shares, ic_val):
    """Black-Litterman max-Sharpe weights from one date's scores. (weights, method, n)."""
    from pypfopt import BlackLittermanModel, EfficientFrontier, black_litterman
    from trader.portfolio.optimiser import _solve

    history = closes.loc[:date]
    S = CovarianceCalculator().from_prices(history[scores.index].tail(COV_LOOKBACK + 1),
                                           trading_days=spec.HORIZON, shrinkage=True)
    sigma = residual_vol(history[S.index])
    tickers = [t for t in S.index if np.isfinite(sigma.get(t, np.nan))]
    S, sigma, s = S.loc[tickers, tickers], sigma[tickers], scores[tickers]

    mcaps = (shares.reindex(tickers) * history[tickers].ffill().iloc[-1]).fillna(FALLBACK_MCAP)
    pi = black_litterman.market_implied_prior_returns(mcaps, risk_aversion=spec.BL_RISK_AVERSION,
                                                      cov_matrix=S)
    # Views are residual: put the market's level back, as PortfolioOptimiser does.
    q, omega = grinold_kahn(s.values, sigma.values, ic_val)
    q = q + float(pi @ (mcaps / mcaps.sum()))
    bl = BlackLittermanModel(S, pi=pi, absolute_views=dict(zip(tickers, q)), omega=omega,
                             tau=spec.BL_TAU)
    ret, cov = bl.bl_returns(), bl.bl_cov()
    try:
        weights, _ = _solve(EfficientFrontier(ret, cov), 'max_sharpe', spec.BL_RISK_AVERSION)
        method = 'max_sharpe'
    except Exception as error:
        print(f"[!] {date.date()}: max_sharpe failed ({error}); using min_volatility.")
        weights, _ = _solve(EfficientFrontier(ret, cov), 'min_volatility', spec.BL_RISK_AVERSION)
        method = 'min_volatility'
    return pd.Series(weights), method, len(tickers)


def backtest(name=FINALIST):
    """Grinold-Kahn views -> Black-Litterman -> weights on each held-out date, plus equal weight."""
    from trader.analysis.rebuild_backtest import analyse_backtest, load_benchmark, load_prices, load_risk_free
    from trader.evaluation.performance import excess_returns
    from trader.evaluation.significance import deflated_sharpe_ratio

    src = heldout_dir(name)
    preds = pd.read_csv(src / "predictions.csv.gz", parse_dates=['date'])
    scores = preds.pivot(index='date', columns='ticker', values='score')
    ic_val = json.loads((src / "metrics.json").read_text())['val_ic']

    path = price_file()
    prices = pd.read_csv(path, usecols=['Date', 'Ticker', 'Close'], parse_dates=['Date'])
    closes = prices.pivot(index='Date', columns='Ticker', values='Close').sort_index()

    # The last rebalance is held for one horizon, like every other: a final row
    # marks where its holding period ends.
    dates = list(scores.index)
    end = closes.index[closes.index.searchsorted(dates[-1]) + spec.HORIZON]
    period = f"{dates[0].date()}_to_{end.date()}"
    out = RUNS_DIR / f"v3_{name}" / "backtests" / period
    if out.exists():
        raise FileExistsError(f"{out} exists: the held-out backtest has already been run.")

    shares = shares_source.load()
    rows, methods, counts = {}, {}, {}
    for date in dates:
        rows[date], methods[date], counts[date] = weights_on(date, scores.loc[date].dropna(),
                                                             closes, shares, ic_val)
        held = rows[date][rows[date] > 0.001]
        print(f"[ok] {date.date()}: {counts[date]} views, {len(held)} holdings, "
              f"top weight {held.max():.1%}", flush=True)
    weights = pd.DataFrame(rows).T.fillna(0.0)
    weights.loc[end] = weights.iloc[-1]
    equal = scores.notna().astype(float)
    equal = equal.div(equal.sum(axis=1), axis=0)
    equal.loc[end] = equal.iloc[-1]

    info = {
        'run': f"v3_{name}", 'data_cutoff': str(spec.CUTOFF), 'test_start': str(dates[0].date()),
        'test_end': str(end.date()), 'n_rebalances': len(dates), 'price_file': path.name,
        'views': f"Grinold-Kahn, validation IC {ic_val:+.4f} x {spec.IC_SHRINK}, "
                 f"Omega = tau sigma^2 (1 - IC^2), tau {spec.BL_TAU} (deviation, see trader/v3/views.py)",
        'sigma': f"trailing {COV_LOOKBACK}-day residual vol, scaled to {spec.HORIZON} days",
        'covariance': f"Ledoit-Wolf, {COV_LOOKBACK}-day lookback, scaled to {spec.HORIZON} days",
        'prior': f"market caps (shares x close, ${FALLBACK_MCAP:,.0f} if unknown), "
                 f"risk aversion {spec.BL_RISK_AVERSION}",
        'n_views_by_date': {str(d.date()): n for d, n in counts.items()},
        'min_volatility_dates': [str(d.date()) for d, m in methods.items() if m != 'max_sharpe'],
        'last_row': 'end marker for the final holding period, not a rebalance',
    }
    n_tried = int(MODELS_TRIED.read_text().rstrip().splitlines()[-1].split('|')[-2])
    results = {}
    for label, w, d in [('bl', weights, out), ('equal_weight', equal, out.with_name(period + '_equal_weight'))]:
        d.mkdir(parents=True)
        w.to_csv(d / "weights_history.csv")
        (d / "backtest_info.json").write_text(json.dumps(
            {**info, 'strategy': 'Black-Litterman max-Sharpe' if label == 'bl'
             else 'equal weight on every scored stock'}, indent=2))
        results[label] = analyse_backtest(d / "weights_history.csv", load_prices(), load_benchmark())

    # analyse_backtest deflates by the backtest's own model count; the plan says every model tried.
    for label, d in [('bl', out), ('equal_weight', out.with_name(period + '_equal_weight'))]:
        equity = pd.read_csv(d / "equity_curve.csv", index_col=0, parse_dates=True).iloc[:, 0]
        dsr = deflated_sharpe_ratio(excess_returns(equity, load_risk_free()), n_trials=n_tried)
        perf = json.loads((d / "honest_performance.json").read_text())
        perf['deflated_sharpe_ledger'] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                          for k, v in dsr.items()}
        (d / "honest_performance.json").write_text(json.dumps(perf, indent=2, default=str))
        print(f"[i] {label}: deflated Sharpe with {n_tried} models tried: {dsr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['score', 'backtest'])
    args = parser.parse_args()
    {'score': score, 'backtest': backtest}[args.step]()


if __name__ == "__main__":
    main()
