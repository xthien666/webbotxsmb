"""Unit tests verifying Hard Gate one-shot hash lock refuses a second run on the same frozen hash."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.evaluation.gate import append_registry_row, run_hard_gate, sha256_json


def test_gate_refuses_second_run_on_same_hash(tmp_path: Path) -> None:
    payload = {
        "prereg_sha256": "a" * 64,
        "payouts_sha256": "b" * 64,
        "discovery_cutoff_date": "2023-12-31",
        "history_start_date": "2005-01-01",
        "include_gbdt": False,
        "strategies": [],
    }
    f_hash = sha256_json(payload)
    frozen_file = tmp_path / "frozen_strategies.json"
    frozen_file.write_text(json.dumps({**payload, "frozen_sha256": f_hash}), encoding="utf-8")

    reg_file = tmp_path / "registry.csv"
    append_registry_row(
        reg_file,
        {
            "timestamp": "2026-12-02T03:00:00",
            "experiment_id": f"a5_gate_{f_hash[:12]}",
            "phase": "a5_hard_gate",
            "target": "lo2_nhay",
            "notes": f"verdict=FAIL;frozen_sha256={f_hash[:16]}",
        },
    )

    with pytest.raises(RuntimeError, match="already executed once"):
        run_hard_gate(
            root=Path(__file__).resolve().parents[1],
            frozen_path=frozen_file,
            registry_path=reg_file,
        )
