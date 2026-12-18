"""Strict t+1 causal pairs backtester with realistic execution costs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cointegration import estimate_ou_half_life
from .kalman import OnlineKalmanHedgeFilter
from .regime import compute_regime_gate


@dataclass
class BacktestConfig:
    entry_z: float = 2.0
    exit_z: float = 0.35
    stop_z: float = 4.0
    min_half_life: float = 5.0
    max_half_life: float = 35.0
    hl_window: int = 60
    round_trip_cost_bps: float = 8.0
    short_borrow_bps_annual: float = 50.0
    kalman_delta: float = 1e-6
    kalman_obs_var: float = 1e-4
    vol_ratio_cap: float = 2.0


@dataclass
class BacktestResult:
    equity_curve: np.ndarray
    daily_returns: np.ndarray
    positions: np.ndarray
    z_score: np.ndarray
    beta: np.ndarray
    sharpe: float
    max_drawdown: float
    total_return: float
    num_trades: int
    win_rate: float


def run_pairs_backtest(
    price_y: np.ndarray,
    price_x: np.ndarray,
    cfg: BacktestConfig | None = None,
) -> BacktestResult:
    """Strictly causal t+1 execution backtest for a cointegrated pair (y, x).

    - Signal computed at close of day t using strictly past/current information.
    - Position changes execute at t+1 (return accrued from t+1 onward).
    - Models half-spread + impact cost (round_trip_cost_bps / 2 per side) and
      daily short borrow accrual.
    """
    cfg = cfg or BacktestConfig()
    y = np.asarray(price_y, dtype=np.float64)
    x = np.asarray(price_x, dtype=np.float64)
    n = len(y)

    log_y = np.log(np.maximum(y, 1e-9))
    log_x = np.log(np.maximum(x, 1e-9))

    kf = OnlineKalmanHedgeFilter(delta=cfg.kalman_delta, obs_var=cfg.kalman_obs_var)
    kout = kf.run(log_x, log_y)
    regime_ok = compute_regime_gate(
        kout.spread, short_win=15, long_win=cfg.hl_window, vol_ratio_cap=cfg.vol_ratio_cap
    )

    desired_pos = np.zeros(n, dtype=np.float64)
    cur_pos = 0.0

    for t in range(cfg.hl_window, n):
        z_t = kout.z_score[t]
        s_win = (
            log_y[t - cfg.hl_window + 1 : t + 1]
            - kout.beta[t] * log_x[t - cfg.hl_window + 1 : t + 1]
        )
        hl_t = estimate_ou_half_life(s_win)
        hl_ok = cfg.min_half_life <= hl_t <= cfg.max_half_life

        if cur_pos == 0.0:
            if regime_ok[t] and hl_ok:
                if z_t <= -cfg.entry_z:
                    cur_pos = 1.0  # Long spread: +y, -beta*x
                elif z_t >= cfg.entry_z:
                    cur_pos = -1.0  # Short spread: -y, +beta*x
        else:
            if (cur_pos > 0 and (z_t >= -cfg.exit_z or z_t <= -cfg.stop_z)) or (
                cur_pos < 0 and (z_t <= cfg.exit_z or z_t >= cfg.stop_z)
            ):
                cur_pos = 0.0

        desired_pos[t] = cur_pos

    # Strict t+1 execution lag: position held during day t was decided at t-1
    held_pos = np.zeros(n, dtype=np.float64)
    held_pos[1:] = desired_pos[:-1]

    ret_y = np.zeros(n, dtype=np.float64)
    ret_x = np.zeros(n, dtype=np.float64)
    ret_y[1:] = y[1:] / y[:-1] - 1.0
    ret_x[1:] = x[1:] / x[:-1] - 1.0

    # Lagged hedge ratio for dollar-neutral gross normalization
    beta_lag = np.ones(n, dtype=np.float64)
    beta_lag[1:] = np.clip(kout.beta[:-1], 0.2, 5.0)

    one_side_cost = (cfg.round_trip_cost_bps * 0.5) / 10000.0
    daily_borrow = (cfg.short_borrow_bps_annual / 10000.0) / 252.0

    daily_ret = np.zeros(n, dtype=np.float64)
    trade_pnls: list[float] = []
    open_pnl = 0.0

    for t in range(1, n):
        gross = 1.0 + abs(beta_lag[t])
        spread_ret = (ret_y[t] - beta_lag[t] * ret_x[t]) / gross
        turnover = abs(held_pos[t] - held_pos[t - 1])
        cost = turnover * one_side_cost + (daily_borrow if held_pos[t] != 0.0 else 0.0)
        r_t = held_pos[t] * spread_ret - cost
        daily_ret[t] = r_t

        if held_pos[t] != 0.0:
            open_pnl += r_t
        if held_pos[t - 1] != 0.0 and held_pos[t] == 0.0:
            trade_pnls.append(open_pnl)
            open_pnl = 0.0

    equity = np.cumprod(1.0 + daily_ret)
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0

    active = daily_ret[cfg.hl_window :]
    std = float(np.std(active, ddof=1)) if len(active) > 2 else 0.0
    sharpe = float(np.sqrt(252.0) * np.mean(active) / std) if std > 1e-12 else 0.0
    win_rate = float(np.mean(np.array(trade_pnls) > 0.0)) if trade_pnls else 0.0

    return BacktestResult(
        equity_curve=equity,
        daily_returns=daily_ret,
        positions=held_pos,
        z_score=kout.z_score,
        beta=kout.beta,
        sharpe=sharpe,
        max_drawdown=float(np.min(dd)),
        total_return=float(equity[-1] - 1.0),
        num_trades=len(trade_pnls),
        win_rate=win_rate,
    )
