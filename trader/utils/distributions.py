"""
Minimal statistical distribution functions, implemented on numpy and the
standard library only.

These exist so that `significance.py` has no third-party dependency beyond
numpy/pandas. The functions are standard textbook implementations and are
accurate to well beyond the precision anyone needs for a p-value.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "normal_cdf", "normal_ppf", "t_sf", "t_two_sided_p",
    "binom_two_sided_p", "skewness", "kurtosis",
]


# ----------------------------------------------------------------------------
# Normal distribution
# ----------------------------------------------------------------------------

def normal_cdf(x: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


# Coefficients for Acklam's inverse normal CDF approximation.
_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]


def normal_ppf(p: float) -> float:
    """
    Inverse standard normal CDF (Acklam's algorithm), refined with one
    Halley step to bring relative error to near machine precision.
    """
    p = float(p)
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf

    p_low, p_high = 0.02425, 1 - 0.02425

    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
             ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)

    # Halley refinement
    e = normal_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


# ----------------------------------------------------------------------------
# Student's t distribution, via the regularised incomplete beta function
# ----------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float, max_iter: int = 300, eps: float = 3e-16) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < eps:
            break

    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))

    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """Upper-tail survival function of Student's t."""
    t, df = float(t), float(df)
    if df <= 0:
        return math.nan
    x = df / (df + t * t)
    p = 0.5 * _betainc(df / 2.0, 0.5, x)
    return p if t > 0 else 1.0 - p


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value for a t statistic."""
    return 2.0 * t_sf(abs(float(t)), df)


# ----------------------------------------------------------------------------
# Binomial
# ----------------------------------------------------------------------------

def binom_two_sided_p(k: int, n: int, p: float = 0.5) -> float:
    """
    Exact two-sided binomial test p-value (the method scipy calls 'two-sided'):
    the total probability of all outcomes no more likely than the observed one.
    """
    k, n = int(k), int(n)
    if n <= 0:
        return math.nan

    def pmf(i: int) -> float:
        return math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))

    observed = pmf(k)
    tol = observed * (1 + 1e-7)
    return float(min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= tol)))


# ----------------------------------------------------------------------------
# Moments
# ----------------------------------------------------------------------------

def skewness(x: np.ndarray) -> float:
    """Biased (population) skewness, matching scipy.stats.skew defaults."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 3:
        return math.nan
    m = a.mean()
    s = np.sqrt(((a - m) ** 2).mean())
    return float(((a - m) ** 3).mean() / s ** 3) if s > 0 else math.nan


def kurtosis(x: np.ndarray, fisher: bool = False) -> float:
    """Biased kurtosis. `fisher=False` returns the non-excess (Pearson) value."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 4:
        return math.nan
    m = a.mean()
    s = np.sqrt(((a - m) ** 2).mean())
    if s <= 0:
        return math.nan
    k = float(((a - m) ** 4).mean() / s ** 4)
    return k - 3.0 if fisher else k
