"""Online 2-state linear Kalman filter for dynamic hedge-ratio estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class KalmanOutput:
    alpha: np.ndarray
    beta: np.ndarray
    spread: np.ndarray
    innovation_std: np.ndarray
    z_score: np.ndarray


class OnlineKalmanHedgeFilter:
    """Tracks time-varying linear relationship y_t = alpha_t + beta_t * x_t + eps_t.

    State vector: theta_t = [alpha_t, beta_t]^T
    Transition  : theta_t = theta_{t-1} + w_t,   w_t ~ N(0, Q)
    Observation : y_t = H_t theta_t + v_t,       H_t = [1, x_t],  v_t ~ N(0, R)

    Strictly causal: at step t, the prediction error e_t and z-score z_t are computed
    from the *prior* state theta_{t|t-1} BEFORE updating with y_t.
    """

    def __init__(
        self,
        delta: float = 1e-4,
        obs_var: float = 1e-3,
        init_beta: float = 1.0,
        init_alpha: float = 0.0,
    ) -> None:
        self.delta = float(delta)
        self.obs_var = float(obs_var)
        self.Q = (self.delta / (1.0 - self.delta)) * np.eye(2, dtype=np.float64)
        self.theta = np.array([init_alpha, init_beta], dtype=np.float64)
        self.P = np.eye(2, dtype=np.float64)

    def step(self, x_t: float, y_t: float) -> tuple[float, float, float, float, float]:
        """Single strictly causal predict-then-update step."""
        # 1. Predict prior state covariance
        P_prior = self.P + self.Q
        H = np.array([1.0, float(x_t)], dtype=np.float64)

        # 2. Prior prediction error (innovation) & innovation variance
        y_hat = float(H @ self.theta)
        e_t = float(y_t - y_hat)
        S_t = float(H @ P_prior @ H + self.obs_var)
        std_t = float(np.sqrt(max(S_t, 1e-12)))
        z_t = e_t / std_t

        # 3. Kalman gain and posterior update
        K_t = (P_prior @ H) / max(S_t, 1e-12)
        self.theta = self.theta + K_t * e_t
        # Joseph-form-like symmetry preservation
        I_KH = np.eye(2, dtype=np.float64) - np.outer(K_t, H)
        self.P = I_KH @ P_prior @ I_KH.T + np.outer(K_t, K_t) * self.obs_var

        return float(self.theta[0]), float(self.theta[1]), e_t, std_t, z_t

    def run(self, x: np.ndarray, y: np.ndarray) -> KalmanOutput:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(x_arr)
        alpha = np.zeros(n, dtype=np.float64)
        beta = np.zeros(n, dtype=np.float64)
        spread = np.zeros(n, dtype=np.float64)
        istd = np.zeros(n, dtype=np.float64)
        z = np.zeros(n, dtype=np.float64)

        for t in range(n):
            alpha[t], beta[t], spread[t], istd[t], z[t] = self.step(x_arr[t], y_arr[t])

        return KalmanOutput(alpha=alpha, beta=beta, spread=spread, innovation_std=istd, z_score=z)
