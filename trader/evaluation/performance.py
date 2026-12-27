"""
Used for backtesting purposes!

Takes the weights the backtester picked (weights_history.csv), the stock
prices and ESGU's prices, and works out what the portfolio would have been
worth each day. That daily series is the equity curve, and the metrics
(return, Sharpe, drawdown, beta etc.) are all calculated from it.

How trading is modelled:
- Weights decided on a day's close are traded at the next day's close. The
  decision uses that day's close, so trading at it too would be look-ahead bias.
- We assume we get exactly the next day's close. Other prices from that day
  (the open, or an average over the day) would also be valid choices.
- If a stock has no price on the trade date, we drop it and share its weight
  among the others in proportion to their size. Leaving that money in cash would
  be more realistic, but this is very rare (1 of about 7,600 positions in the
  saved backtests, checked 2026-12-26).
- Nothing is traded between rebalances, so the weights drift with prices.
- Fees (15bp by default) are only charged on the amount actually traded.
- Each period starts from the value the last one finished on, and no day is
  in two periods, so nothing gets counted twice.

Uses 'Adj Close' (includes dividends) where available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_FEE_BPS = 15.0  # 0.15% per unit traded

# ----------------------------------------------------------------------------
# Price handling
# ----------------------------------------------------------------------------

def build_price_panel(data: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Long price file (one row per date and ticker) to a wide table with dates
    as rows and tickers as columns.
    """
    if price_col not in data.columns or data[price_col].isna().all():
        price_col = "Close"

    panel = (
        data[["Date", "Ticker", price_col]]
        .dropna(subset=[price_col])
        .drop_duplicates(subset=["Date", "Ticker"], keep="last")
        .pivot(index="Date", columns="Ticker", values=price_col)
        .sort_index()
    )
    panel.index = pd.to_datetime(panel.index)
    return panel


# ----------------------------------------------------------------------------
# Equity curve
# ----------------------------------------------------------------------------

def build_equity_curve(
    weights_history: pd.DataFrame,
    prices: pd.DataFrame,
    fee_bps: float = DEFAULT_FEE_BPS,
    initial_value: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Daily portfolio value from the table of rebalance weights.

    Each row of weights_history is traded on the next day's close and held
    until the next row. 
    
    Note: The last row marks where the final period ends, so those weights never 
    get held (they would be for the +1 month to the backtest!)

    Example: starting at 1.0 with 60% in A and 40% in B. Over the month A
    goes up 10% and B goes down 5%:

        value = 0.6 * 1.10 + 0.4 * 0.95 = 0.66 + 0.38 = 1.04
        A is now 0.66 / 1.04 = 63.5% of the portfolio, B is 36.5%

    If next month's target is 60/40 again, we sell 3.5% of A and buy 3.5% of
    B. That's 7% turnover, so the fee is 0.07 * 0.15% = about 0.01%, and the
    next month starts from 1.04 minus that.

    weights_history: target weights, dates x tickers, one row per rebalance.
    prices: prices, dates x tickers (from build_price_panel).
    fee_bps: fee per unit traded, in basis points (15 = 0.15%).
    initial_value: starting value.

    Returns the daily equity curve (empty if no period had any prices) and a
    ledger with one row per period: dates, return before and after fees, fee,
    turnover and number of positions.
    """
    weights_history = weights_history.copy()
    weights_history.index = pd.to_datetime(weights_history.index)
    weights_history = weights_history.sort_index()

    rebalance_dates = list(weights_history.index)
    if len(rebalance_dates) < 2:
        raise ValueError("Need at least two rebalance dates to build a curve.")

    # We trade on the trading day after each decision. If the data runs out
    # first, use the last day we have.
    trade_pos = prices.index.searchsorted(rebalance_dates, side="right")
    trade_dates = prices.index[np.minimum(trade_pos, len(prices.index) - 1)]

    # Both lists get one entry per period (rebalance to rebalance):
    #   daily_values      the portfolio's value on each day of the period. Joined
    #                     together at the end to make the equity curve.
    #   period_summaries  one row about the period: dates, return, fee, turnover
    #                     and number of positions. These become the ledger.
    daily_values: list[pd.Series] = []
    period_summaries: list[dict] = []

    value = initial_value
    prev_drifted = pd.Series(0.0, index=weights_history.columns)  # current weights after drift

    for i, decided in enumerate(rebalance_dates[:-1]):
        start, end = trade_dates[i], trade_dates[i + 1]

        target = weights_history.loc[decided].fillna(0.0)
        target = target[target.abs() > 1e-9]

        # Turnover is everything bought or sold to get from the current weights
        # to the target, including stocks we drop entirely.
        # 1.0 for first period since we start fresh.
        aligned_prev = prev_drifted.reindex(target.index).fillna(0.0)
        dropped = prev_drifted.drop(labels=target.index, errors="ignore")
        turnover = float((target - aligned_prev).abs().sum() + dropped.abs().sum())

        cost = turnover * fee_bps / 10_000.0
        value *= (1.0 - cost)

        window = prices.loc[(prices.index >= start) & (prices.index <= end)]
        held = [t for t in target.index if t in window.columns]

        # Nothing we can price this period, so just record the fee.
        if not held or len(window) < 2:
            period_summaries.append({
                "decided": decided, "start": start, "end": end, "gross_return": 0.0,
                "cost": cost, "net_return": -cost,
                "turnover": turnover, "n_positions": len(held),
            })
            prev_drifted = target
            continue

        # ffill means a stock that stops trading just sits at its last price
        # rather than going to zero.
        sub = window[held].ffill()
        base = sub.iloc[0]
        valid = base.notna() & (base > 0)

        # Drop anything with no price on the trade date and rescale the rest
        # so the weights still add up to 1.
        sub = sub.loc[:, valid[valid].index]
        w = target[sub.columns]
        w = w / w.sum() if w.sum() != 0 else w

        # Each stock's price relative to the trade date, weighted and summed,
        # gives how much the portfolio has grown by each day.
        rel = sub.divide(sub.iloc[0], axis=1)
        growth = rel.mul(w, axis=1).sum(axis=1)

        period_equity = growth * value
        if daily_values:
            # First day of this period is the last day of the previous one.
            daily_values.append(period_equity.iloc[1:])
        else:
            # Put the pre-fee value on the very first day so the opening fee
            # shows up as a loss on day one.
            period_equity.iloc[0] = initial_value
            daily_values.append(period_equity)

        gross_return = float(growth.iloc[-1] - 1.0)
        value = float(period_equity.iloc[-1])

        # Weights at the end of the period, used for next period's turnover.
        end_rel = rel.iloc[-1] * w
        prev_drifted = (end_rel / end_rel.sum()).reindex(weights_history.columns).fillna(0.0)

        period_summaries.append({
            "decided": decided, "start": start, "end": end,
            "gross_return": gross_return,
            "cost": cost,
            "net_return": (1 + gross_return) * (1 - cost) - 1,
            "turnover": turnover,
            "n_positions": int(len(sub.columns)),
        })

    if not daily_values:
        return pd.Series(dtype=float), pd.DataFrame(period_summaries)

    equity = pd.concat(daily_values).sort_index()
    equity = equity[~equity.index.duplicated(keep="first")]

    return equity, pd.DataFrame(period_summaries)


def benchmark_equity(
    benchmark: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_value: float = 1.0,
    price_col: str = "Close",
) -> pd.Series:
    """
    We scale the start to be on initial_value so that it can 
    go on the same chart as the strategy. 
    
    Note: Its Close is already dividend-adjusted (auto_adjust=True in the download).
    """
    bm = benchmark.copy()
    bm["Date"] = pd.to_datetime(bm["Date"])
    bm = bm.set_index("Date").sort_index()
    bm = bm.loc[(bm.index >= start) & (bm.index <= end), price_col].ffill()

    if bm.empty:
        return pd.Series(dtype=float)
    return bm / bm.iloc[0] * initial_value


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def excess_returns(
    equity: pd.Series,
    risk_free_rate: float | pd.Series = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> pd.Series:
    """
    Daily returns minus what cash would have earned that day.

    risk_free_rate is a yearly rate (0.04 = 4%), either one number or a series
    by date. With a series, each day uses the rate known the day before.
    """
    rets = equity.dropna().sort_index().pct_change().dropna()
    if isinstance(risk_free_rate, pd.Series):
        known = risk_free_rate.dropna().sort_index().shift(1).dropna()
        risk_free_rate = known.reindex(rets.index, method="ffill")
        if risk_free_rate.isna().any():
            raise ValueError("Risk-free rates start after the equity curve does.")
    return rets - risk_free_rate / periods_per_year


def performance_metrics(
    equity: pd.Series,
    risk_free_rate: float | pd.Series = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict:
    """
    Stats on the equity curve by itself:

        total_return    end value / start value - 1
        cagr            total return converted to a yearly rate (compound annual growth rate)
        ann_volatility  std of daily returns, annualised
        sharpe          mean daily return above cash / its std, annualised
        sortino         same as Sharpe but divided by downside deviation: square
                        each day's shortfall below cash (other days count as 0),
                        average over all days, take the root
        max_drawdown    biggest fall from a previous high
        calmar          cagr / max drawdown
        hit_rate_daily  fraction of days that were up

    """
    equity = equity.dropna().sort_index()
    rets = equity.pct_change().dropna()

    if len(rets) < 2:
        return {"error": "insufficient data"}

    n_years = len(rets) / periods_per_year
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1.0) if n_years > 0 else np.nan

    ann_vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year))
    excess = excess_returns(equity, risk_free_rate, periods_per_year)
    sharpe = float(excess.mean() / excess.std(ddof=1) * np.sqrt(periods_per_year)) if excess.std(ddof=1) > 0 else np.nan

    downside_dev = float(np.sqrt((excess.clip(upper=0) ** 2).mean() * periods_per_year))
    sortino = float(excess.mean() * periods_per_year / downside_dev) if downside_dev > 0 else np.nan

    dd = drawdown_series(equity)
    max_dd = float(dd.min())

    return {
        "n_days": int(len(rets)),
        "n_years": round(float(n_years), 2),
        "total_return": total_return,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else np.nan,
        "hit_rate_daily": float((rets > 0).mean()),
        "best_day": float(rets.max()),
        "worst_day": float(rets.min()),
    }


def compare_to_benchmark(
    equity: pd.Series,
    benchmark: pd.Series,
    risk_free_rate: float | pd.Series = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict:
    """
    Strategy against the benchmark (ESGU), from daily returns:

        excess_total_return  our total return minus ESGU's
        beta                 how much we move when ESGU moves (1.2 means we
                             tend to go up 1.2% on a day ESGU goes up 1%)
        alpha_annualised     return above cash that beta doesn't explain, annualised
        tracking_error       std of (our return - ESGU's), annualised
        information_ratio    average of (our return - ESGU's), annualised,
                             divided by tracking error
    """
    joined = pd.concat([equity.rename("p"), benchmark.rename("b")], axis=1).dropna()
    if len(joined) < 3:
        return {"error": "insufficient overlap"}

    pr = joined["p"].pct_change().dropna()
    br = joined["b"].pct_change().dropna()
    common = pr.index.intersection(br.index)
    pr, br = pr.loc[common], br.loc[common]

    var_b = float(br.var(ddof=1))
    beta = float(pr.cov(br) / var_b) if var_b > 0 else np.nan
    # Both sides are measured above cash, otherwise a low-beta portfolio gets
    # credit for the interest it could have earned anyway.
    pe = excess_returns(joined["p"], risk_free_rate, periods_per_year)
    be = excess_returns(joined["b"], risk_free_rate, periods_per_year)
    alpha_ann = float((pe.mean() - beta * be.mean()) * periods_per_year) if not np.isnan(beta) else np.nan

    active = pr - br
    te = float(active.std(ddof=1) * np.sqrt(periods_per_year))

    return {
        "beta": beta,
        "alpha_annualised": alpha_ann,
        "tracking_error": te,
        "information_ratio": float(active.mean() * periods_per_year / te) if te > 0 else np.nan,
        "benchmark_total_return": float(joined["b"].iloc[-1] / joined["b"].iloc[0] - 1.0),
        "excess_total_return": float(
            joined["p"].iloc[-1] / joined["p"].iloc[0] - joined["b"].iloc[-1] / joined["b"].iloc[0]
        ),
    }


def format_report(metrics: dict, comparison: dict | None = None, title: str = "PERFORMANCE") -> str:
    """Formats the two metric dicts for printing to the console."""
    lines = [f"\n{'=' * 62}", title, "=" * 62]

    pct = {"total_return", "cagr", "ann_volatility", "max_drawdown",
           "hit_rate_daily", "best_day", "worst_day"}
    for k, v in metrics.items():
        if isinstance(v, float) and k in pct:
            lines.append(f"  {k:<26} {v:>12.2%}")
        elif isinstance(v, float):
            lines.append(f"  {k:<26} {v:>12.3f}")
        else:
            lines.append(f"  {k:<26} {v:>12}")

    if comparison:
        lines += ["", "  --- vs benchmark ---"]
        pct_c = {"alpha_annualised", "tracking_error", "benchmark_total_return", "excess_total_return"}
        for k, v in comparison.items():
            if isinstance(v, float) and k in pct_c:
                lines.append(f"  {k:<26} {v:>12.2%}")
            elif isinstance(v, float):
                lines.append(f"  {k:<26} {v:>12.3f}")
            else:
                lines.append(f"  {k:<26} {v:>12}")

    lines.append("=" * 62)
    return "\n".join(lines)
