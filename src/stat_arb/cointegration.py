"""Cointegration screening and Ornstein-Uhlenbeck half-life estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PairScreeningResult:
    hedge_ratio_ols: float
    intercept_ols: float
    adf_t_stat: float
    half_life_days: float
    is_cointegrated: bool


def estimate_ou_half_life(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life via AR(1) on spread diffs.

    Model: Δs_t = c + λ s_{t-1} + ε_t,  half-life = -ln(2) / λ  (for λ < 0).
    Returns np.inf if the spread is non-mean-reverting (λ >= 0).
    """
    s = np.asarray(spread, dtype=np.float64)
    if len(s) < 15:
        return float("inf")
    s_lag = s[:-1]
    ds = np.diff(s)
    X = np.column_stack([np.ones_like(s_lag), s_lag])
    coef, *_ = np.linalg.lstsq(X, ds, rcond=None)
    lam = float(coef[1])
    if lam >= -1e-9:
        return float("inf")
    return float(-np.log(2.0) / lam)


def adf_t_stat_no_trend(series: np.ndarray, max_lags: int = 1) -> float:
    """Compute Augmented Dickey-Fuller (ADF) t-statistic for unit-root testing.

    H0: series has a unit root (λ = 0). More negative values reject H0 more strongly.
    MacKinnon 5% critical value for 2-variable Engle-Granger residuals is ≈ -3.34.
    """
    y = np.asarray(series, dtype=np.float64)
    n = len(y)
    if n < max_lags + 12:
        return 0.0

    dy = np.diff(y)
    y_lag = y[:-1]

    start = max_lags
    target = dy[start:]
    cols = [np.ones(len(target)), y_lag[start:]]
    for lag in range(1, max_lags + 1):
        cols.append(dy[start - lag : len(dy) - lag])
    X = np.column_stack(cols)

    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    dof = max(len(target) - X.shape[1], 1)
    sigma2 = float(np.dot(resid, resid) / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se_lam = float(np.sqrt(max(cov[1, 1], 1e-18)))
    return float(beta[1] / se_lam)


def screen_pair_point_in_time(
    y: np.ndarray,
    x: np.ndarray,
    adf_threshold: float = -3.10,
    min_half_life: float = 5.0,
    max_half_life: float = 35.0,
) -> PairScreeningResult:
    """Strictly causal point-in-time Engle-Granger + OU half-life screen."""
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    X = np.column_stack([np.ones_like(x_arr), x_arr])
    coef, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    spread = y_arr - (alpha + beta * x_arr)

    adf_t = adf_t_stat_no_trend(spread, max_lags=1)
    hl = estimate_ou_half_life(spread)
    ok = (adf_t <= adf_threshold) and (min_half_life <= hl <= max_half_life)
    return PairScreeningResult(
        hedge_ratio_ols=beta,
        intercept_ols=alpha,
        adf_t_stat=adf_t,
        half_life_days=hl,
        is_cointegrated=bool(ok),
    )
