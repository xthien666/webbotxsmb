"""E5 (Candidate): GPU-ready PyTorch 1D-CNN + GRU Sequence Expert with residual prior anchor."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.experts.base import BaseExpert
from src.features.builder import STATION_TO_ID

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class _CausalSeqNet(nn.Module):
        """Compact 1D-CNN + GRU network anchored at logit(prior_prob) to resist noise overfitting."""

        def __init__(self, in_dim: int, n_stations: int, hidden_dim: int, dropout: float, prior_prob: float) -> None:
            super().__init__()
            self.prior_logit = math.log(prior_prob / (1.0 - prior_prob))
            self.conv = nn.Sequential(
                nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
            self.station_emb = nn.Embedding(n_stations, 8)
            self.norm = nn.LayerNorm(hidden_dim + 8)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim + 8, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 100),
            )
            # Zero-init final layer so predictions start cleanly at prior_prob
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, seq_x: torch.Tensor, station_id: torch.Tensor) -> torch.Tensor:
            # seq_x: (B, W, D) -> Conv1d expects (B, D, W)
            c = self.conv(seq_x.transpose(1, 2)).transpose(1, 2)
            out, _ = self.gru(c)
            last_h = out[:, -1, :]
            st_e = self.station_emb(station_id)
            fused = self.norm(torch.cat([last_h, st_e], dim=-1))
            delta_logits = self.head(fused)
            return self.prior_logit + delta_logits


class E5SequenceGPUExpert(BaseExpert):
    """
    Strictly causal PyTorch 1D-CNN + GRU sequence expert (auto-uses CUDA GPU on Google Colab).
    Uses discrete multi-hot daily outcomes (100) + head/tail densities (20) + station one-hot (6)
    over window [t-W .. t-1] plus target day t's known station_id.
    """

    name = "e5_seq_gru"

    def __init__(
        self,
        target: str = "loto27",
        seq_len: int = 30,
        rolling_window_days: int = 1095,
        retrain_every_days: int = 60,
        hidden_dim: int = 64,
        dropout: float = 0.4,
        epochs: int = 12,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        device: str | None = None,
    ) -> None:
        super().__init__(target=target)
        self.seq_len = int(seq_len)
        self.rolling_window_days = int(rolling_window_days)
        self.retrain_every_days = int(retrain_every_days)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        if HAS_TORCH:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        else:
            self.device = None
        self.model = None
        self.last_train_idx = -10_000
        self._daily_repr: np.ndarray | None = None
        self._station_ids: np.ndarray | None = None

    def reset(self) -> None:
        self.model = None
        self.last_train_idx = -10_000
        self._daily_repr = None
        self._station_ids = None

    @staticmethod
    def _encode_days(y: np.ndarray, meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Encode each day t into a 126-dim vector: 100 binary hits + 10 head + 10 tail + 6 station one-hot."""
        n = len(y)
        y_mat = y.reshape(n, 10, 10)
        head_dens = y_mat.sum(axis=2) / 10.0  # (N, 10)
        tail_dens = y_mat.sum(axis=1) / 10.0  # (N, 10)
        st_ids = meta["station"].map(STATION_TO_ID).fillna(0).astype(int).to_numpy()
        st_oh = np.eye(6, dtype=np.float32)[np.clip(st_ids, 0, 5)]
        daily = np.concatenate([y.astype(np.float32), head_dens.astype(np.float32), tail_dens.astype(np.float32), st_oh], axis=1)
        return daily, np.clip(st_ids, 0, 5).astype(np.int64)

    def _fit_window(self, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        if not HAS_TORCH:
            self.model = None
            return

        if self._daily_repr is None or len(self._daily_repr) != len(y):
            self._daily_repr, self._station_ids = self._encode_days(y, meta)

        start_idx = max(self.seq_len, end_idx - self.rolling_window_days)
        if end_idx - start_idx < 120:
            self.model = None
            return

        # Build strictly causal sequences: target day t uses [t-seq_len .. t-1]
        seqs = []
        sts = []
        ys = []
        for t in range(start_idx, end_idx):
            seqs.append(self._daily_repr[t - self.seq_len : t])
            sts.append(self._station_ids[t])
            ys.append(y[t])

        X_seq = np.stack(seqs, axis=0)
        st_arr = np.array(sts, dtype=np.int64)
        y_arr = np.stack(ys, axis=0).astype(np.float32)

        # Temporal internal validation split (last 15% of rolling window) for early stopping
        val_n = max(30, int(len(X_seq) * 0.15))
        tr_n = len(X_seq) - val_n

        torch.manual_seed(42)
        model = _CausalSeqNet(
            in_dim=X_seq.shape[-1],
            n_stations=6,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            prior_prob=self.prior_prob,
        ).to(self.device)

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        ds_tr = TensorDataset(
            torch.from_numpy(X_seq[:tr_n]),
            torch.from_numpy(st_arr[:tr_n]),
            torch.from_numpy(y_arr[:tr_n]),
        )
        dl_tr = DataLoader(ds_tr, batch_size=self.batch_size, shuffle=True)

        Xv = torch.from_numpy(X_seq[tr_n:]).to(self.device)
        sv = torch.from_numpy(st_arr[tr_n:]).to(self.device)
        yv = torch.from_numpy(y_arr[tr_n:]).to(self.device)

        # Evaluate epoch-0 baseline (zero-init head => exact Tier-WOR prior_prob)
        # so the neural network only overrides the exact prior if it beats it on
        # internal temporal validation.
        model.eval()
        with torch.no_grad():
            best_val = float(loss_fn(model(Xv, sv), yv).item())
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        patience = 3
        bad = 0

        for _ in range(self.epochs):
            model.train()
            for bx, bs, by in dl_tr:
                bx, bs, by = bx.to(self.device), bs.to(self.device), by.to(self.device)
                opt.zero_grad()
                logits = model(bx, bs)
                loss = loss_fn(logits, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(Xv, sv), yv).item())
            if vloss < best_val - 2e-5:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.last_train_idx = end_idx

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        self._fit_window(y, meta, end_idx)

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if not HAS_TORCH or y_hist is None or meta_hist is None or day_idx < self.seq_len:
            return np.full(100, self.prior_prob, dtype=np.float64)

        if self.model is None or (day_idx - self.last_train_idx) >= self.retrain_every_days:
            self._fit_window(y_hist, meta_hist, day_idx)

        if self.model is None or self._daily_repr is None:
            return np.full(100, self.prior_prob, dtype=np.float64)

        seq = self._daily_repr[day_idx - self.seq_len : day_idx][None, :, :]
        st_id = np.array([self._station_ids[day_idx]], dtype=np.int64)
        with torch.no_grad():
            logits = self.model(
                torch.from_numpy(seq).to(self.device),
                torch.from_numpy(st_id).to(self.device),
            )
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy().astype(np.float64)
        return np.clip(probs, 1e-4, 1.0 - 1e-4)
