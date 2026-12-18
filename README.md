# Kalman-Filtered Statistical Arbitrage Engine

Adaptive cointegration and Ornstein-Uhlenbeck (OU) mean-reversion pairs trading pipeline with an online 2-state Kalman filter, volatility-regime gating, and strict `t+1` causal execution backtesting.

## Key Modules
- `src/stat_arb/cointegration.py`: Point-in-time Engle-Granger ADF screening & OU half-life estimator ($\tau_{1/2} = -\ln 2 / \lambda$).
- `src/stat_arb/kalman.py`: Strictly causal online Kalman filter (`predict` before `update`) tracking dynamic hedge ratio $\beta_t$, intercept $\alpha_t$, and innovation z-score $z_t = e_t / \sqrt{S_t}$.
- `src/stat_arb/regime.py`: Causal short/long realized volatility ratio gate to suppress entries during structural breaks.
- `src/stat_arb/backtester.py`: Strict `t+1` execution lag backtester modeling round-trip spread/impact costs (8 bps) and annualized short borrow fees.
- `tests/test_stat_arb.py`: Includes a **3.5× Future-Corruption Zero-Leakage Proof** verifying `0.0` divergence before the cutoff.

## Quickstart
```bash
pip install -r requirements.txt
python tests/test_stat_arb.py
python run_backtest.py
```
