"""E7 (v3): Full 27-Prize Physical Ball-Cage Empirical Bayes Expert (Tens & Units cages per station)."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.data.schema import slot_prob_to_loto27_wor
from src.experts.base import BaseExpert
from src.experts.e1_bayesian import _james_stein_shrink


class E7FullCageBayesExpert(BaseExpert):
    """
    Exploits all 27 daily ball drops in the Tens cage (0..9) and Units cage (0..9) per draw station
    (27x sample efficiency over G.DB alone), using James-Stein Empirical Bayes shrinkage and exact
    XSMB Tier-WOR combinatorics.
    """

    name = "e7_cage_bayes"

    def __init__(
        self,
        target: str = "loto27",
        half_life_days: float = 730.0,
        safety_factor: float = 1.25,
    ) -> None:
        super().__init__(target=target)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.safety_factor = float(safety_factor)
        self.reset()

    def reset(self) -> None:
        self.global_tens = np.zeros(10, dtype=np.float64)
        self.global_units = np.zeros(10, dtype=np.float64)
        self.global_drops = 0.0
        self.station_tens: dict[str, np.ndarray] = {}
        self.station_units: dict[str, np.ndarray] = {}
        self.station_drops: dict[str, float] = {}

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        for t in range(end_idx):
            self.update_day(y[t], meta.iloc[t], t)

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if self.global_drops < 500.0:
            return np.full(100, self.prior_prob, dtype=np.float64)

        p_tens_g = _james_stein_shrink(
            self.global_tens, self.global_drops, 0.10, min_trials=500.0, safety_factor=self.safety_factor
        )
        p_tens_g = p_tens_g / p_tens_g.sum()
        p_units_g = _james_stein_shrink(
            self.global_units, self.global_drops, 0.10, min_trials=500.0, safety_factor=self.safety_factor
        )
        p_units_g = p_units_g / p_units_g.sum()

        st = str(meta_row["station"])
        st_drops = self.station_drops.get(st, 0.0)
        if st_drops >= 300.0:
            p_tens = _james_stein_shrink(
                self.station_tens[st], st_drops, p_tens_g, min_trials=300.0, safety_factor=self.safety_factor
            )
            p_tens = p_tens / p_tens.sum()
            p_units = _james_stein_shrink(
                self.station_units[st], st_drops, p_units_g, min_trials=300.0, safety_factor=self.safety_factor
            )
            p_units = p_units / p_units.sum()
        else:
            p_tens, p_units = p_tens_g, p_units_g

        p_slot = (p_tens[:, None] * p_units[None, :]).reshape(100)
        p_slot = p_slot / p_slot.sum()

        if self.target == "gdb_last2":
            return np.clip(p_slot, 1e-5, 1.0 - 1e-5)

        return slot_prob_to_loto27_wor(p_slot)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        # Read exact 27-slot drop counts AFTER predicting day_idx
        loto_str = meta_row.get("loto_27") if isinstance(meta_row, pd.Series) else None
        if isinstance(loto_str, str) and len(loto_str) > 0:
            tokens = loto_str.split(",")
            tens_cnt = np.zeros(10, dtype=np.float64)
            units_cnt = np.zeros(10, dtype=np.float64)
            for tok in tokens:
                if len(tok) == 2 and tok.isdigit():
                    tens_cnt[int(tok[0])] += 1.0
                    units_cnt[int(tok[1])] += 1.0
            drops = float(tens_cnt.sum())
        else:
            mat = y_day.reshape(10, 10)
            tens_cnt = mat.sum(axis=1)
            units_cnt = mat.sum(axis=0)
            drops = float(tens_cnt.sum())

        if drops <= 0.0:
            return

        self.global_tens = self.global_tens * self.decay + tens_cnt
        self.global_units = self.global_units * self.decay + units_cnt
        self.global_drops = self.global_drops * self.decay + drops

        st = str(meta_row["station"])
        if st not in self.station_tens:
            self.station_tens[st] = np.zeros(10, dtype=np.float64)
            self.station_units[st] = np.zeros(10, dtype=np.float64)
            self.station_drops[st] = 0.0

        self.station_tens[st] = self.station_tens[st] * self.decay + tens_cnt
        self.station_units[st] = self.station_units[st] * self.decay + units_cnt
        self.station_drops[st] = self.station_drops[st] * self.decay + drops
