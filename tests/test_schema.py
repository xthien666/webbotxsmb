"""Schema and data-integrity tests for Pha 0 canonical tables."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def _require_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    draws_path = PROCESSED_DIR / "draws.parquet"
    events_path = PROCESSED_DIR / "events.parquet"
    if not draws_path.exists() or not events_path.exists():
        pytest.skip("Canonical parquet files not generated yet")
    return pd.read_parquet(draws_path), pd.read_parquet(events_path)


def test_draws_uniqueness_and_order() -> None:
    draws, _ = _require_processed()
    assert len(draws) > 7000
    assert not draws["draw_date"].duplicated().any()
    assert draws["draw_date"].is_monotonic_increasing


def test_prize_zero_padding_preserved() -> None:
    draws, _ = _require_processed()
    for col in PRIZE_COLS:
        exp_len = PRIZE_LENGTHS[col]
        vals = draws[col].astype(str)
        assert vals.str.match(rf"^\d{{{exp_len}}}$").all(), f"Malformed values in {col}"
        # Ensure leading zeros actually appear in large multi-decade dataset
        assert (vals.str.startswith("0")).any(), f"No leading zeros found in {col}; possible int coercion"


def test_events_no_lookahead() -> None:
    draws, events = _require_processed()
    assert len(draws) == len(events)
    assert (events["draw_date"] == draws["draw_date"]).all()
    assert (events["as_of_date"] <= events["draw_date"]).all()
    assert (events["days_since_prev_draw"] >= 1).all()
