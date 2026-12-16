"""
Module:      svi.py
Description: Raw SVI (Stochastic Volatility Inspired) parameterization of the
             implied total-variance smile, with weighted least-squares
             calibration and static-arbitrage diagnostics.

Author:      Sun Xue
Created:     2026-12-16
License:     MIT

The raw SVI smile (Gatheral, 2004) gives total implied variance as a function
of log-moneyness k = ln(K / F):

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

with implied volatility  sigma_imp(k) = sqrt(w(k) / T).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SVIParams:
    """Raw SVI parameters for a single expiry."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma])


def svi_total_variance(k: np.ndarray, p: SVIParams) -> np.ndarray:
    """Total implied variance w(k) under raw SVI."""
    x = k - p.m
    return p.a + p.b * (p.rho * x + np.sqrt(x * x + p.sigma * p.sigma))


def svi_implied_vol(k: np.ndarray, t: float, p: SVIParams) -> np.ndarray:
    """Implied volatility sigma(k) = sqrt(w(k) / T)."""
    w = np.maximum(svi_total_variance(k, p), 1e-12)
    return np.sqrt(w / t)


def durrleman_g(k: np.ndarray, p: SVIParams) -> np.ndarray:
    """
    Durrleman's condition g(k). A smile is free of butterfly arbitrage
    when g(k) >= 0 for all k (equivalently, the implied density is >= 0).
    """
    x = k - p.m
    root = np.sqrt(x * x + p.sigma * p.sigma)
    w = svi_total_variance(k, p)
    w1 = p.b * (p.rho + x / root)                      # dw/dk
    w2 = p.b * p.sigma * p.sigma / root**3             # d2w/dk2
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2


def calibrate_svi(
    k: np.ndarray,
    market_vol: np.ndarray,
    t: float,
    weights: np.ndarray | None = None,
) -> SVIParams:
    """
    Fit raw SVI to one expiry by weighted least squares on total variance.

    Weights let the fit trust liquid strikes (e.g. vega or 1 / bid-ask spread)
    more than illiquid wings. Bounds keep b >= 0, |rho| < 1 and sigma > 0;
    a penalty term enforces a + b * sigma * sqrt(1 - rho^2) >= 0, which keeps
    the minimum total variance non-negative.
    """
    k = np.asarray(k, dtype=float)
    w_mkt = np.asarray(market_vol, dtype=float) ** 2 * t
    wts = np.ones_like(k) if weights is None else np.asarray(weights, float)
    sqrt_wts = np.sqrt(wts / wts.sum())

    def residuals(x: np.ndarray) -> np.ndarray:
        p = SVIParams(*x)
        res = sqrt_wts * (svi_total_variance(k, p) - w_mkt)
        min_var = p.a + p.b * p.sigma * np.sqrt(1 - p.rho**2)
        penalty = 10.0 * max(0.0, -min_var)
        return np.append(res, penalty)

    # Data-driven starting level: ATM total variance.
    w_atm = np.interp(0.0, k, w_mkt)
    # Bounds tied to the quoted strike range keep the fit from drifting
    # into degenerate shapes (e.g. a vertex far outside the data).
    k_span = k.max() - k.min()
    lower = [-w_mkt.max(), 0.0, -0.999, k.min(), 1e-3]
    upper = [w_mkt.max(), 2.0, 0.999, k.max(), k_span]

    best = None
    # Multi-start: the SVI objective is non-convex in (rho, m, sigma).
    for rho0 in (-0.6, -0.2, 0.2):
        for m0 in (0.0, 0.25 * k.min(), 0.25 * k.max()):
            for s0 in (0.05, 0.2):
                x0 = np.array([0.5 * w_atm, 0.1, rho0, m0, s0])
                x0 = np.clip(x0, np.array(lower) + 1e-6,
                             np.array(upper) - 1e-6)
                sol = least_squares(residuals, x0, bounds=(lower, upper),
                                    method="trf", x_scale="jac")
                if best is None or sol.cost < best.cost:
                    best = sol
    return SVIParams(*best.x)


def has_calendar_arbitrage(
    k_grid: np.ndarray, expiries: list[float], params: list[SVIParams]
) -> bool:
    """Total variance must be non-decreasing in maturity at every k."""
    w = np.array([svi_total_variance(k_grid, p) for p in params])
    order = np.argsort(expiries)
    return bool(np.any(np.diff(w[order], axis=0) < -1e-10))
