"""Unit tests for YouTube 7-Channel Few-Shot RAG corpus loading, anti-leakage retrieval, and Gemini/fallback parsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.arena.llm_service import GeminiRouter
from src.arena.youtube_rag import (
    YOUTUBE_CHANNELS,
    generate_youtube_bot_picks_rag,
    get_youtube_corpus_stats,
    invalidate_youtube_corpus_cache,
    load_youtube_corpus,
    retrieve_fewshot_examples,
)


class _DummyRouter(GeminiRouter):
    def __init__(self, payload: dict[str, Any] | None) -> None:
        self.api_key = "dummy-key" if payload is not None else ""
        self.primary_model = "gemini-3-flash-preview"
        self.lite_model = "gemini-3.1-flash-lite"
        self.timeout = 5.0
        self._payload = payload

    def generate(self, *args: Any, **kwargs: Any) -> tuple[str | None, str]:
        if self._payload is None:
            return None, "local_fallback"
        return json.dumps(self._payload, ensure_ascii=False), "gemini-3.1-flash-lite"


def test_youtube_corpus_and_causal_fewshot_retrieval() -> None:
    root = Path(__file__).resolve().parents[1]
    invalidate_youtube_corpus_cache()
    assert len(YOUTUBE_CHANNELS) == 7

    corpus = load_youtube_corpus(root)
    stats = get_youtube_corpus_stats(root)
    assert stats["total_records"] >= 14
    assert stats["channels"]["hoang_minh_bac"]["verified_records"] >= 14

    # Strict anti-leakage: target_date='2026-12-07' MUST exclude '2026-12-07' and '2026-12-08'
    shots = retrieve_fewshot_examples(
        corpus,
        channel_key="hoang_minh_bac",
        active_event_codes=["EVT_HEAD_TAIL_MUTE", "EVT_MULTI_HIT_YESTERDAY"],
        target_date="2026-12-07",
        k=3,
    )
    assert len(shots) == 3
    for sh in shots:
        assert sh["target_date"] < "2026-12-07"
        assert sh["verified"] is True


def test_youtube_rag_live_parse_and_fallback() -> None:
    root = Path(__file__).resolve().parents[1]
    fallback = [
        {"number": "67", "weight": 0.30, "reason": "Song thủ 67-76"},
        {"number": "76", "weight": 0.20, "reason": "Lót 76"},
        {"number": "30", "weight": 0.20, "reason": "Song thủ 30-03"},
        {"number": "03", "weight": 0.15, "reason": "Lót 03"},
        {"number": "61", "weight": 0.15, "reason": "Khung 3N"},
    ]

    # 1. Mocked live Gemini JSON response
    mock_router = _DummyRouter(
        {
            "lo_picks": [
                {"number": "14", "weight": 0.30, "reason": "Song thủ nghiêng kết 14-41"},
                {"number": "41", "weight": 0.20, "reason": "Con lót 41"},
                {"number": "67", "weight": 0.20, "reason": "Bám đầu 6 câm bật hồi"},
                {"number": "76", "weight": 0.15, "reason": "Song thủ 67-76"},
                {"number": "61", "weight": 0.15, "reason": "Lô khung 3N tỷ lệ 1:3:6"},
            ],
            "de2_pick": "64",
            "de3_pick": "864",
            "channel_note": "Đầu tuần bám bộ 64-46",
        }
    )
    res_live = generate_youtube_bot_picks_rag(
        router=mock_router,
        channel_key="hoang_minh_bac",
        draw_date="2026-12-07",
        station="ha_noi",
        weekday_vi="Thứ Hai",
        active_event_codes=["EVT_HEAD_TAIL_MUTE"],
        causal_context={"prev_gdb_last2": "49"},
        fallback_picks=fallback,
        fallback_de2="64",
        fallback_de3="364",
        root=root,
    )
    assert res_live["used_rag_llm"] is True
    assert len(res_live["picks"]) == 5
    assert res_live["de2_pick"] == "64"
    assert res_live["de3_pick"] == "864"
    assert "RAG·gemini-3.1-flash-lite" in res_live["picks"][0]["reason"]

    # 2. Unconfigured router cleanly falls back to Layer 1 picks
    off_router = _DummyRouter(None)
    res_fb = generate_youtube_bot_picks_rag(
        router=off_router,
        channel_key="hoang_minh_bac",
        draw_date="2026-12-07",
        station="ha_noi",
        weekday_vi="Thứ Hai",
        active_event_codes=["EVT_HEAD_TAIL_MUTE"],
        causal_context={"prev_gdb_last2": "49"},
        fallback_picks=fallback,
        fallback_de2="64",
        fallback_de3="364",
        root=root,
    )
    assert res_fb["used_rag_llm"] is False
    assert res_fb["picks"] == fallback
    assert res_fb["de2_pick"] == "64"
    assert res_fb["de3_pick"] == "364"
