"""Unit tests for Safe Rule DSL (rejects invalid/unsafe fields) and Agent Chatbot number lookup."""

from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError

from src.arena.chatbot import extract_user_numbers, handle_chat_message, tool_lookup_number_picks
from src.arena.engine import commit_next_draw, seed_historical_arena
from src.arena.rule_dsl import RuleCondition, RuleSpec, run_rule_backtest, translate_vietnamese_to_rule


def test_rule_dsl_validation_and_backtest() -> None:
    # Unsafe / non-existent field must be rejected strictly by Pydantic
    with pytest.raises(ValidationError):
        RuleSpec(conditions=[RuleCondition(field="__import__('os').system('dir')", op="eq", value=1)])

    spec, _ = translate_vietnamese_to_rule("chọn các số gan trên 10 ngày và đuôi chẵn", router=None)
    fields = {c.field for c in spec.conditions}
    assert "gap_loto" in fields and "is_even" in fields

    root = Path(__file__).resolve().parents[1]
    res = run_rule_backtest(root, spec)
    assert res["n_bets"] > 100
    assert res["ending_cb"] >= 0.0
    assert 0.0 <= res["permutation_p"] <= 1.0


def test_chatbot_number_extraction_and_bot_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")  # test deterministic local path cleanly
    n2, n3 = extract_user_numbers("Hôm nay 2026 tôi chọn số 05, 27 và 3 càng 689 xem top 5 bot nào trùng")
    assert n2 == ["05", "27"]
    assert n3 == ["689"]

    root = Path(__file__).resolve().parents[1]
    db_file = tmp_path / "chat_arena.db"
    seed_historical_arena(root, n_days=30, db_path=db_file, use_llm_commentary=False)
    commit_next_draw(root, fetch_external=False, db_path=db_file)

    lookup = tool_lookup_number_picks(root, numbers_2=["05", "27"], visibility_mode="LIVE_PREVIEW", db_path=db_file)
    assert lookup["picks_hidden"] is False
    assert len(lookup["matches_2d"]) == 2
    assert lookup["matches_2d"][0]["dossier_21y"]["total_draws_21y"] > 7000

    reply = handle_chat_message(
        root,
        message="Hôm nay tôi chọn số 05 và 27, có AI bot nào trùng không?",
        visibility_mode="LIVE_PREVIEW",
        db_path=db_file,
    )
    assert "05" in reply["detected_numbers_2d"] and "27" in reply["detected_numbers_2d"]
    assert len(reply["cards"]) >= 1
    assert "05" in reply["reply_md"]
