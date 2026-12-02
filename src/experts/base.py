"""Base interface for XSMB probability experts."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import (
    EXACT_LO2_COUNT_MEAN,
    EXACT_LO3_COUNT_MEAN,
    EXACT_XIEN2_PRIOR,
)
from src.data.schema import EXACT_LOTO27_PRIOR

TARGET_SPECS: dict[str, tuple[int, str, float]] = {
    "loto27": (100, "binary", EXACT_LOTO27_PRIOR),
    "gdb_last2": (100, "binary", 0.01),
    "de2": (100, "binary", 0.01),
    "lo2_nhay": (100, "count", EXACT_LO2_COUNT_MEAN),
    "de3": (1000, "binary", 0.001),
    "lo3_nhay": (1000, "count", EXACT_LO3_COUNT_MEAN),
    "xien2": (4950, "binary", EXACT_XIEN2_PRIOR),
}


class BaseExpert(ABC):
    """Common interface for all causal daily probability/count experts."""

    name: str

    def __init__(self, target: str = "loto27") -> None:
        if target not in TARGET_SPECS:
            raise ValueError(f"Unsupported target: {target}")
        self.target = target
        n_classes, output_kind, prior_prob = TARGET_SPECS[target]
        self.n_classes = int(n_classes)
        self.output_kind = str(output_kind)
        self.prior_prob = float(prior_prob)

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state before a fresh walk-forward run."""

    @abstractmethod
    def warmup(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta: pd.DataFrame,
        end_idx: int,
    ) -> None:
        """Initialize state using strictly historical indices [0, end_idx)."""

    @abstractmethod
    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Return calibrated/raw probability vector of shape (100,) BEFORE seeing y[day_idx]."""

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        """Observe true outcome y_day AFTER prediction (optional for online experts)."""
        return None
