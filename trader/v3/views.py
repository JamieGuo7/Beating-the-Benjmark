"""
Black-Litterman views from a cross-sectional score (Grinold-Kahn).

    Q_i     = IC x sigma_i x z_i
    Omega_ii = tau x sigma_i^2 (1 - IC^2)
"""

import numpy as np

from trader.v3 import spec


def grinold_kahn(scores, sigma, ic_val, shrink=spec.IC_SHRINK, tau=spec.BL_TAU):
    """(Q, Omega) for one date's stocks. Omega is diagonal, returned as a matrix."""
    scores, sigma = np.asarray(scores, float), np.asarray(sigma, float)
    ic = float(np.clip(ic_val * shrink, -0.99, 0.99))
    sd = scores.std()
    z = (scores - scores.mean()) / sd if sd > 0 else np.zeros_like(scores)
    q = ic * sigma * z
    omega = np.diag(tau * sigma ** 2 * (1 - ic ** 2))
    return q, omega
