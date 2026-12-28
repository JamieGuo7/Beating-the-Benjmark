"""
A t-stat above about 2 (p-value below 5%) is the usual bar

For some motivation for these tests, four ways a result can look better than it is:

1. Good and bad days can cluster, so there is less evidence than the number of
   days suggests. See newey_west_sharpe_tstat.
2. Try hundreds of things and the best one looks good by luck. See
   deflated_sharpe_ratio.
3. 21-day returns measured every day share 20 of their 21 days, so they are
   nearly the same observation. See overlap_adjusted_proportion_ci.
4. With one model per stock, some beat 50% by chance, so we test them as a
   group. See cross_sectional_skill_test.

References
----------
Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
Lopez de Prado (2018), "Advances in Financial Machine Learning", ch. 4 & 7.
Newey & West (1987), "A Simple, Positive Semi-Definite, Heteroskedasticity and
Autocorrelation Consistent Covariance Matrix".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.utils.distributions import (
    normal_cdf,
    normal_ppf,
    t_two_sided_p,
    binom_two_sided_p,
    skewness,
    kurtosis,
)

TRADING_DAYS = 252


# ----------------------------------------------------------------------------
# Autocorrelation-robust Sharpe inference
# ----------------------------------------------------------------------------

def newey_west_sharpe_tstat(returns: pd.Series, lags: int | None = None) -> dict:
    """
    Null hypothesis is that Sharpe is 0 (no return vs cash)
    - We have a two sided test against this.

    A basic t-test treats every day as independent. This is not the case here!
    - If good days tend to follow good days, the average has less evidence that assumed 
    
    Newey-West increases the standard error to match (or decrease it if days tend to reverse).
    - Standard error is how far measured average can be by luck
    - t stat = average / standard error
    

    Reading the t-stat (ignore the sign, minus just means we lost to cash):
    - below 1: nothing
    - 1 to 2:  suggestive, but not yet significant
    - above 2: significant at the usual 5% level (1.96 exactly)
    - above 3: strong. 

    returns: daily returns above cash.
    lags: how many days back to look for a relationship. The default is a
        standard rule based on sample size, 4 for a year of daily data.

    Main outputs: t_stat_hac, p_value, and autocorr_inflation (1.08 means the
    error bar is 8% wider than the basic one).
    """
    r = pd.Series(returns).dropna().astype(float)
    n = len(r)
    if n < 10:
        return {"error": "insufficient data"}

    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    lags = max(0, min(lags, n - 2))

    mu = r.mean()
    sigma = r.std(ddof=1)
    if sigma == 0:
        return {"error": "zero variance"}

    sharpe = mu / sigma
    demeaned = (r - mu).values

    # Start with the ordinary variance, then add how related each day is to the
    # days before it. Further back counts for less.
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    lrv = gamma0
    for lag in range(1, lags + 1):
        cov = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
        lrv += 2 * (1 - lag / (lags + 1)) * cov
    lrv = max(lrv, 1e-16)

    se_mu = np.sqrt(lrv / n)
    t_stat = mu / se_mu
    p_value = 2 * (1 - normal_cdf(abs(t_stat)))

    # How much wider the error bar is than the basic one. Above 1 means related
    # days were making the result look more certain than it is.
    inflation = float(np.sqrt(lrv / gamma0)) if gamma0 > 0 else np.nan

    return {
        "n_obs": n,
        "lags_used": lags,
        "sharpe_per_period": float(sharpe),
        "sharpe_annualised": float(sharpe * np.sqrt(TRADING_DAYS)),
        "t_stat_hac": float(t_stat),
        "p_value": float(p_value),
        "significant_5pct": bool(p_value < 0.05),
        "autocorr_inflation": inflation,
    }


# ----------------------------------------------------------------------------
# Deflated Sharpe ratio
# ----------------------------------------------------------------------------

def expected_max_sharpe(n_trials: int, variance_across_trials: float = 1.0) -> float:
    if n_trials < 2:
        return 0.0
    gamma = 0.5772156649015329  # Euler-Mascheroni
    e1 = normal_ppf(1 - 1 / n_trials)
    e2 = normal_ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(variance_across_trials) * ((1 - gamma) * e1 + gamma * e2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    variance_across_trials: float | None = None,
) -> dict:
    """
    Deflated Sharpe Ratio is not a good name, a better one would be probablistic
    sharpe ratio as this is a form of confidence.
    
    This compares our best Sharpe and the number of trials with what the expected 
    best Sharpe would be from running n_trials of no skill. It outputs a score.

    Example, the 2024 backtest: its Sharpe was 2.44, but the best of 287 trials
    with no skill would be expected to reach about 2.92. It scores 0.32, and
    0.95 is needed to pass.

    The score is our confidence that the true Sharpe is above that lucky level.
    It is not the probability that the strategy has skill. It also allows for
    skew and fat tails, but not for related days (newey_west_sharpe_tstat does).

    returns: daily returns above cash, for the strategy that was picked.
    n_trials: how many things were tried before picking it. Count every model
        and setting. The maths treats them as independent.
    variance_across_trials: how spread out the trials' Sharpes are, in daily
        units, not annualised. By default, the spread luck alone would give over
        this many days, 1/(n-1).
    """
    r = pd.Series(returns).dropna().astype(float)
    n = len(r)
    if n < 10:
        return {"error": "insufficient data"}

    sigma = r.std(ddof=1)
    if sigma == 0:
        return {"error": "zero variance"}

    sr = float(r.mean() / sigma)
    skew = float(skewness(r.values))
    kurt = float(kurtosis(r.values, fisher=False))

    if variance_across_trials is None:
        variance_across_trials = 1.0 / (n - 1)

    sr_star = expected_max_sharpe(n_trials, variance_across_trials)

    # Error bar on the Sharpe, allowing for skew and fat tails.
    denom = 1.0 - skew * sr + ((kurt - 1) / 4.0) * sr ** 2
    denom = max(denom, 1e-12)
    se_sr = np.sqrt(denom / (n - 1))

    dsr = float(normal_cdf((sr - sr_star) / se_sr)) if se_sr > 0 else np.nan

    return {
        "n_obs": n,
        "n_trials": n_trials,
        "variance_across_trials": float(variance_across_trials),
        "sharpe_per_period": sr,
        "sharpe_annualised": float(sr * np.sqrt(TRADING_DAYS)),
        "expected_max_sharpe_under_null": sr_star,
        "expected_max_sharpe_annualised": float(sr_star * np.sqrt(TRADING_DAYS)),
        "skew": skew,
        "kurtosis": kurt,
        "deflated_sharpe_ratio": dsr,
        "passes_95pct": bool(dsr > 0.95) if not np.isnan(dsr) else False,
    }


# ----------------------------------------------------------------------------
# Overlapping-label corrections
# ----------------------------------------------------------------------------

def effective_sample_size(n_obs: int, horizon: int) -> float:
    """
    We have many independent observations which overlap.
    e.g. 272 daily readings of a 21-day return are worth about 272 / 21 = 13.
    """
    if horizon <= 1:
        return float(n_obs)
    return float(n_obs) / float(horizon)


def overlap_adjusted_proportion_ci(
    successes: int | float,
    n_obs: int,
    horizon: int,
    confidence: float = 0.95,
    null_value: float = 0.5,
) -> dict:
    p_hat = float(successes) if successes <= 1 else float(successes) / n_obs
    n_eff = effective_sample_size(n_obs, horizon)

    z = normal_ppf(1 - (1 - confidence) / 2)
    se_naive = np.sqrt(p_hat * (1 - p_hat) / n_obs)
    se_eff = np.sqrt(p_hat * (1 - p_hat) / n_eff)

    z_naive = (p_hat - null_value) / se_naive if se_naive > 0 else np.nan
    z_eff = (p_hat - null_value) / se_eff if se_eff > 0 else np.nan

    return {
        "accuracy": p_hat,
        "n_obs": n_obs,
        "n_effective": round(n_eff, 1),
        "horizon": horizon,
        "se_naive": float(se_naive),
        "se_overlap_adjusted": float(se_eff),
        "ci_naive": (float(p_hat - z * se_naive), float(p_hat + z * se_naive)),
        "ci_overlap_adjusted": (float(p_hat - z * se_eff), float(p_hat + z * se_eff)),
        "z_naive": float(z_naive),
        "z_overlap_adjusted": float(z_eff),
        "p_value_overlap_adjusted": float(2 * (1 - normal_cdf(abs(z_eff)))) if not np.isnan(z_eff) else np.nan,
        "significant_5pct": bool(abs(z_eff) > 1.96) if not np.isnan(z_eff) else False,
    }


def cross_sectional_skill_test(accuracies: pd.Series, null_value: float = 50.0) -> dict:
    """
    Are the per-stock models better than guessing, when judged as a group?

    Two checks, with our results:
    - t-test: is the average accuracy above 50%? (51.7%, t = 2.88)
    - binomial test: do more than half the models beat 50%? (158 of 274, p = 0.013)

    Both look significant however there are assumptions:
    - They assume the models are separate evidence. Stocks mostly move together,
      so when one model is right, most are. It's like students copying.
    - Stocks go up more often than down, so always saying "up" can beat 50%
      without any skill.

    accuracies: one per model, in percent (52.2, not 0.522).
    null_value: accuracy from guessing, in percent.
    """
    a = pd.Series(accuracies).dropna().astype(float)
    n = len(a)
    if n < 5:
        return {"error": "insufficient data"}

    se = a.std(ddof=1) / np.sqrt(n)
    t_stat = (a.mean() - null_value) / se if se > 0 else np.nan
    p_val = t_two_sided_p(t_stat, n - 1) if se > 0 else np.nan
    frac_above = float((a > null_value).mean())
    binom_p = binom_two_sided_p(int((a > null_value).sum()), n, 0.5)

    return {
        "n_models": n,
        "mean_accuracy": float(a.mean()),
        "median_accuracy": float(a.median()),
        "std_accuracy": float(a.std(ddof=1)),
        "t_stat_vs_null": float(t_stat),
        "p_value": float(p_val),
        "fraction_above_null": frac_above,
        "binomial_p_value": binom_p,
        "significant_5pct": bool(p_val < 0.05),
    }
