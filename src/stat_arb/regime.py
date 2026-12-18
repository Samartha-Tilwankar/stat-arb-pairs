"""Causal volatility-regime and variance-ratio classifier."""

from __future__ import annotations

import numpy as np


def compute_regime_gate(
    spread: np.ndarray,
    short_win: int = 15,
    long_win: int = 60,
    vol_ratio_cap: float = 2.0,
) -> np.ndarray:
    """Returns boolean array where True indicates a benign mean-reverting regime.

    Suppresses new entries during volatility spikes (structural breaks) where
    short-window realized spread volatility exceeds `vol_ratio_cap` times long-window vol.
    Strictly causal: index t uses only observations <= t.
    """
    s = np.asarray(spread, dtype=np.float64)
    n = len(s)
    gate = np.zeros(n, dtype=bool)
    ds = np.diff(s, prepend=s[0])

    for t in range(long_win, n):
        vol_s = float(np.std(ds[t - short_win + 1 : t + 1], ddof=1))
        vol_l = float(np.std(ds[t - long_win + 1 : t + 1], ddof=1))
        ratio = vol_s / max(vol_l, 1e-12)
        gate[t] = ratio <= vol_ratio_cap
    return gate
