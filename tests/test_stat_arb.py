"""Unit tests & zero-lookahead proofs for stat_arb."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from stat_arb import (
    BacktestConfig,
    OnlineKalmanHedgeFilter,
    estimate_ou_half_life,
    run_pairs_backtest,
)


def test_ou_half_life_recovery() -> None:
    rng = np.random.default_rng(101)
    true_hl = 14.0
    lam = -np.log(2.0) / true_hl
    s = np.zeros(4000)
    for t in range(1, len(s)):
        s[t] = s[t - 1] + lam * s[t - 1] + rng.normal(0.0, 0.01)
    est = estimate_ou_half_life(s)
    assert abs(est - true_hl) < 2.5, f"Expected ~{true_hl}, got {est}"


def test_kalman_tracks_time_varying_beta() -> None:
    rng = np.random.default_rng(202)
    n = 600
    # Zero-mean fluctuating factor ensures intercept and slope are well-identified
    x = np.cumsum(rng.normal(0.0, 0.05, n))
    x = x - np.mean(x)
    beta_true = np.where(np.arange(n) < 300, 1.0, 1.5)
    y = 0.2 + beta_true * x + rng.normal(0.0, 0.005, n)

    out = OnlineKalmanHedgeFilter(delta=2e-3, obs_var=1e-4).run(x, y)
    assert abs(out.beta[280] - 1.0) < 0.08, f"Expected ~1.0, got {out.beta[280]:.4f}"
    assert abs(out.beta[-1] - 1.5) < 0.08, f"Expected ~1.5, got {out.beta[-1]:.4f}"


def test_strict_zero_lookahead_future_corruption() -> None:
    rng = np.random.default_rng(303)
    n = 400
    log_x = np.cumsum(rng.normal(0.0, 0.01, n)) + 4.5
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.93 * spread[t - 1] + rng.normal(0.0, 0.01)
    y = np.exp(1.2 * log_x + spread)
    x = np.exp(log_x)

    cfg = BacktestConfig(entry_z=1.5)
    base = run_pairs_backtest(y, x, cfg)

    # Corrupt future prices after cutoff t = 250 by 3.5x
    cutoff = 250
    y_corr = y.copy()
    x_corr = x.copy()
    y_corr[cutoff + 1 :] *= 3.5
    x_corr[cutoff + 1 :] *= 0.4
    corr = run_pairs_backtest(y_corr, x_corr, cfg)

    # Every signal, position, and equity point up to cutoff must match identically (0.0 diff)
    assert np.max(np.abs(base.equity_curve[: cutoff + 1] - corr.equity_curve[: cutoff + 1])) == 0.0
    assert np.max(np.abs(base.z_score[: cutoff + 1] - corr.z_score[: cutoff + 1])) == 0.0
    assert np.array_equal(base.positions[: cutoff + 1], corr.positions[: cutoff + 1])


if __name__ == "__main__":
    test_ou_half_life_recovery()
    test_kalman_tracks_time_varying_beta()
    test_strict_zero_lookahead_future_corruption()
    print("ALL STAT-ARB TESTS & ZERO-LOOKAHEAD PROOFS PASSED")
