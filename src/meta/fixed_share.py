"""Online Meta-Learners: Fixed-Share Hedge & Fixed-Share Exponentiated Gradient on mixture log-loss."""

from __future__ import annotations

import numpy as np


def binary_log_loss_mean(p: np.ndarray, y: np.ndarray) -> float:
    """Mean binary log-loss across classes for a single day."""
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    loss = -(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip))
    return float(loss.mean())


def poisson_log_loss_mean(mu: np.ndarray, y: np.ndarray) -> float:
    """Mean Poisson deviance/negative log-likelihood (proper scoring rule for count targets)."""
    mu_clip = np.clip(mu, 1e-6, None)
    loss = mu_clip - y * np.log(mu_clip)
    return float(loss.mean())


class FixedShareHedge:
    """
    Online exponential-weights aggregation with fixed-share mixing.
    Supports:
    - mode='hedge' or mode='eg' (Exponentiated Gradient directly on mixture loss)
    - loss_kind='binary' (Bernoulli log-loss) or 'poisson' (count targets lo2_nhay/lo3_nhay)
    """

    def __init__(
        self,
        expert_names: list[str],
        eta: float = 10.0,
        alpha_share: float = 0.005,
        mode: str = "hedge",
        loss_kind: str = "binary",
    ) -> None:
        if mode not in ("hedge", "eg"):
            raise ValueError(f"Unsupported meta-learner mode: {mode}")
        if loss_kind not in ("binary", "poisson"):
            raise ValueError(f"Unsupported loss_kind: {loss_kind}")
        self.expert_names = list(expert_names)
        self.n_experts = len(expert_names)
        self.eta = float(eta)
        self.alpha_share = float(alpha_share)
        self.mode = mode
        self.loss_kind = loss_kind
        self.weights = np.full(self.n_experts, 1.0 / self.n_experts, dtype=np.float64)

    def reset(self) -> None:
        self.weights = np.full(self.n_experts, 1.0 / self.n_experts, dtype=np.float64)

    def combine(self, expert_probs: np.ndarray) -> np.ndarray:
        """Combine (M, K) expert predictions using current weights."""
        p_ens = np.dot(self.weights, expert_probs)
        if self.loss_kind == "poisson":
            return np.clip(p_ens, 1e-6, None)
        return np.clip(p_ens, 1e-6, 1.0 - 1e-6)

    def _loss_fn(self, pred: np.ndarray, y_day: np.ndarray) -> float:
        if self.loss_kind == "poisson":
            return poisson_log_loss_mean(pred, y_day)
        return binary_log_loss_mean(pred, y_day)

    def update(self, expert_probs: np.ndarray, y_day: np.ndarray) -> np.ndarray:
        """Update weights after observing true outcome y_day."""
        losses = np.array(
            [self._loss_fn(expert_probs[i], y_day) for i in range(self.n_experts)],
            dtype=np.float64,
        )

        if self.mode == "eg":
            p_mix = self.combine(expert_probs)
            if self.loss_kind == "poisson":
                # d/d w_i mean_k [p_mix_k - y_k log(p_mix_k)] = mean_k [P_{i,k} * (1 - y_k / p_mix_k)]
                dl_dp = 1.0 - (y_day / p_mix)
            else:
                # d L(w) / d w_i = mean_k [ -y_k * P_{i,k} / p_mix_k + (1 - y_k) * P_{i,k} / (1 - p_mix_k) ]
                dl_dp = -(y_day / p_mix) + ((1.0 - y_day) / (1.0 - p_mix))
            grad = np.mean(expert_probs * dl_dp[None, :], axis=1)
            signal = grad - grad.min()
        else:
            signal = losses - losses.min()

        w_tilde = self.weights * np.exp(-self.eta * signal)
        w_sum = w_tilde.sum()
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            w_tilde = np.full(self.n_experts, 1.0 / self.n_experts, dtype=np.float64)
        else:
            w_tilde /= w_sum

        self.weights = (1.0 - self.alpha_share) * w_tilde + (self.alpha_share / self.n_experts)
        return losses
