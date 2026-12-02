"""Cryptographic SHA-256 Commit-Reveal protocol and LIVE_PREVIEW / COMMIT_REVEAL visibility guard."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from typing import Any


VALID_VISIBILITY_MODES = ("LIVE_PREVIEW", "COMMIT_REVEAL")


def get_visibility_mode(override: str | None = None) -> str:
    mode = (override or os.environ.get("ARENA_VISIBILITY_MODE", "LIVE_PREVIEW")).strip().upper()
    if mode not in VALID_VISIBILITY_MODES:
        return "LIVE_PREVIEW"
    return mode


def generate_nonce() -> str:
    return secrets.token_hex(16)


def build_commitment_payload(draw_date: str, nonce: str, entries: list[dict[str, Any]]) -> tuple[str, str]:
    """Serialize daily allocations canonically and return (canonical_json, sha256_hex)."""
    payload = {
        "draw_date": str(draw_date),
        "nonce": str(nonce),
        "entries": entries,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, digest


def verify_commitment(canonical_json: str, expected_sha256: str) -> bool:
    """Verify SHA-256 integrity of a canonical commitment payload."""
    actual = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return secrets.compare_digest(actual, expected_sha256.strip().lower())


def format_public_commitment(
    row: dict[str, Any],
    visibility_mode: str | None = None,
) -> dict[str, Any]:
    """
    Apply visibility policy to a commitment row:
      - If status == 'REVEALED': always return full entries, nonce, canonical_json & verification flag.
      - If status == 'LOCKED' and visibility_mode == 'COMMIT_REVEAL':
          HIDE entries, nonce, and payload_json strictly (returns only sha256_hash & timestamps).
      - If status == 'LOCKED' and visibility_mode == 'LIVE_PREVIEW':
          Expose full pre-draw allocations alongside the locked sha256_hash so users can inspect
          all AI picks before 18:30 while still proving immutability at 18:35 settlement.
    """
    mode = get_visibility_mode(visibility_mode)
    status = str(row["status"]).upper()
    base: dict[str, Any] = {
        "draw_date": row["draw_date"],
        "committed_at": row["committed_at"],
        "sha256_hash": row["sha256_hash"],
        "status": status,
        "revealed_at": row.get("revealed_at"),
        "visibility_mode": mode,
    }

    if status != "REVEALED" and mode == "COMMIT_REVEAL":
        base["picks_hidden"] = True
        base["notice"] = "Chế độ COMMIT_REVEAL đang bật: danh sách số ẩn sau mã băm SHA-256 cho đến khi mở khóa lúc 18:35."
        base["entries"] = None
        base["nonce"] = None
        base["canonical_json"] = None
        base["verified_sha256"] = None
        return base

    canonical = str(row["payload_json"])
    parsed = json.loads(canonical)
    base["picks_hidden"] = False
    base["entries"] = parsed.get("entries", [])
    base["nonce"] = row["nonce"] if status == "REVEALED" else None
    base["canonical_json"] = canonical if status == "REVEALED" else None
    base["verified_sha256"] = verify_commitment(canonical, row["sha256_hash"])
    return base
