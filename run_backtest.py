"""End-to-end runnable demo for the Kalman-Filtered Statistical Arbitrage Engine."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from stat_arb import BacktestConfig, run_pairs_backtest, screen_pair_point_in_time


def generate_cointegrated_pair(n: int = 1000, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Asset X: geometric random walk
    log_x = np.cumsum(rng.normal(0.0002, 0.016, size=n)) + np.log(100.0)
    # Gently drifting hedge ratio (1.18 -> 1.22 over 4 years)
    beta_true = np.linspace(1.18, 1.22, n)
    # Ornstein-Uhlenbeck stationary spread (half-life ~ 12 days)
    lam = -np.log(2.0) / 12.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t - 1] + lam * spread[t - 1] + rng.normal(0.0, 0.014)
    log_y = 0.25 + beta_true * (log_x - np.log(100.0)) + np.log(100.0) + spread
    return np.exp(log_y), np.exp(log_x)


def main() -> None:
    y, x = generate_cointegrated_pair(n=1000, seed=7)
    screen = screen_pair_point_in_time(np.log(y[:250]), np.log(x[:250]))
    print(
        f"In-Sample Screen (first 250d) | OLS beta={screen.hedge_ratio_ols:.3f} | "
        f"ADF t={screen.adf_t_stat:.2f} | Half-Life={screen.half_life_days:.1f}d | "
        f"Pass={screen.is_cointegrated}"
    )

    cfg = BacktestConfig(entry_z=1.75, exit_z=0.30, round_trip_cost_bps=8.0)
    res = run_pairs_backtest(y, x, cfg)
    print(
        f"Causal OOS Backtest (net 8bps RT) | Sharpe={res.sharpe:.2f} | "
        f"Return={res.total_return * 100:.2f}% | MaxDD={res.max_drawdown * 100:.2f}% | "
        f"Trades={res.num_trades} | WinRate={res.win_rate * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
