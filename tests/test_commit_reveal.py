"""Unit tests for SHA-256 Commit-Reveal tamper detection and LIVE_PREVIEW vs COMMIT_REVEAL guard."""

from __future__ import annotations

from src.arena.commit_reveal import build_commitment_payload, format_public_commitment, verify_commitment


def test_sha256_tamper_detection_and_visibility_modes() -> None:
    entries = [{"agent_id": "bot_lo_gan", "allocations": [{"number_str": "27", "alloc_cb": 60000}]}]
    canonical, digest = build_commitment_payload("2026-12-02", "nonce1234", entries)
    assert verify_commitment(canonical, digest) is True

    # Modifying even a single digit MUST fail SHA-256 verification
    tampered = canonical.replace("27", "28")
    assert verify_commitment(tampered, digest) is False

    locked_row = {
        "draw_date": "2026-12-02",
        "committed_at": "2026-12-02T17:00:00",
        "sha256_hash": digest,
        "nonce": "nonce1234",
        "status": "LOCKED",
        "revealed_at": None,
        "payload_json": canonical,
    }

    # COMMIT_REVEAL MUST hide entries & payload when LOCKED
    hidden_view = format_public_commitment(locked_row, visibility_mode="COMMIT_REVEAL")
    assert hidden_view["picks_hidden"] is True
    assert hidden_view["entries"] is None
    assert hidden_view["canonical_json"] is None
    assert hidden_view["sha256_hash"] == digest

    # LIVE_PREVIEW exposes entries alongside SHA-256 hash before draw time
    live_view = format_public_commitment(locked_row, visibility_mode="LIVE_PREVIEW")
    assert live_view["picks_hidden"] is False
    assert live_view["entries"] == entries
    assert live_view["verified_sha256"] is True

    # Once REVEALED, both modes expose full entries + nonce + canonical_json for client-side verify
    revealed_row = {**locked_row, "status": "REVEALED", "revealed_at": "2026-12-02T18:35:00"}
    rev_view = format_public_commitment(revealed_row, visibility_mode="COMMIT_REVEAL")
    assert rev_view["picks_hidden"] is False
    assert rev_view["nonce"] == "nonce1234"
    assert rev_view["canonical_json"] == canonical
    assert rev_view["verified_sha256"] is True
