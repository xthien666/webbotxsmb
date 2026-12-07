"""11 Arena AI Bots: 8 Gambler's Fallacy / Event Bots + Martingale + v4 Kelly Guard + E0 Uniform Benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN
from src.arena.events_detector import DetectedEvent
from src.arena.llm_service import GeminiRouter, generate_event_bot_picks_llm
from src.data.schema import EXACT_LOTO27_PRIOR
from src.experts.e4_transition import E4TransitionExpert
from src.experts.e8_count_wor import E8CountWORExpert
from src.experts.e9_three_digit_bayes import E9ThreeDigitBayesExpert
from src.strategy.ev_kelly import PayoutSpec, size_kelly_day


@dataclass(frozen=True)
class AgentMeta:
    agent_id: str
    display_name: str
    category: str
    sizing_rule: str
    event_trigger_code: str
    description: str
    weakness_note: str


AGENT_CATALOG: list[AgentMeta] = [
    AgentMeta(
        agent_id="bot_lo_gan",
        display_name="Bot Lô Gan Cực Đại",
        category="Ngụy biện Mean Reversion",
        sizing_rule="Đều tay 3% NAV (×1.6 khi chạm đỉnh gan)",
        event_trigger_code="EVT_EXTREME_GAP",
        description="Ưu tiên Top 5 số có số ngày vắng mặt và gap_zscore cao nhất.",
        weakness_note="Ngụy biện con bạc: lồng cầu không có trí nhớ theo số ngày vắng mặt.",
    ),
    AgentMeta(
        agent_id="bot_bat_trend",
        display_name="Bot Bắt Trend Nóng",
        category="Ngụy biện Hot-Hand",
        sizing_rule="Theo tự tin 3.5% NAV (×1.5 khi chuỗi nóng)",
        event_trigger_code="EVT_HOT_STREAK",
        description="Ưu tiên Top 5 số xuất hiện dày nhất trong 7–14 kỳ (EWMA nhanh).",
        weakness_note="Hot-Hand Fallacy: chuỗi nóng ngắn hạn thường hồi quy về trung bình.",
    ),
    AgentMeta(
        agent_id="bot_nhay_kep",
        display_name="Bot Săn Nháy Kép & Lô Rơi",
        category="Sự kiện Nháy Kép / Rơi",
        sizing_rule="2.5% NAV (lên 5% khi kỳ trước nổ >=3 nháy)",
        event_trigger_code="EVT_MULTI_HIT_YESTERDAY",
        description="Đánh theo số vừa nổ >=2 nháy, số rơi G.ĐB/G.1 và số lộn kỳ trước.",
        weakness_note="Tín hiệu prev_lo2_multi_hit không bền vững trên toàn bộ 2005–2026.",
    ),
    AgentMeta(
        agent_id="bot_cam_dau_duoi",
        display_name="Bot Câm Đầu – Câm Đuôi",
        category="Sự kiện Đầu/Đuôi Câm",
        sizing_rule="1.5% ngày thường (bung 5% khi có đầu/đuôi câm)",
        event_trigger_code="EVT_HEAD_TAIL_MUTE",
        description="Tăng mạnh phân bổ vào chữ số đầu hoặc đuôi vừa câm kỳ trước.",
        weakness_note="Không có cơ chế bù trừ giữa các kỳ quay độc lập.",
    ),
    AgentMeta(
        agent_id="bot_bong_cham",
        display_name="Bot Tổng – Chạm – Bóng Âm Dương",
        category="Quy tắc Số học Dân gian",
        sizing_rule="3% NAV (×1.5 khi G.ĐB kỳ trước là kép)",
        event_trigger_code="EVT_GDB_DOUBLE",
        description="Chọn theo bóng dương, bóng âm, trùng tổng và chạm G.ĐB kỳ trước.",
        weakness_note="Quét BH-FDR 21 năm xác nhận tỷ lệ trúng tương đương ngẫu nhiên.",
    ),
    AgentMeta(
        agent_id="bot_cau_lag1",
        display_name="Bot Cầu Vị Trí Lag-1",
        category="Cầu Ghép & Chuyển Tiếp",
        sizing_rule="Theo tự tin 3.5% NAV (×1.8 khi cầu thông >=3d)",
        event_trigger_code="EVT_BRIDGE_STREAK_3D",
        description="Kết hợp ma trận chuyển tiếp E4 và các cặp cầu vị trí đang ăn thông.",
        weakness_note="Selection bias: cầu thông quá khứ không tăng xác suất ngày mai.",
    ),
    AgentMeta(
        agent_id="bot_lich_dai",
        display_name="Bot Chu Kỳ Đài & Lịch Âm",
        category="Sự kiện Lịch & Đài",
        sizing_rule="2.5% NAV (lên 4.5% mùng 1/Rằm/Tết/sau nghỉ)",
        event_trigger_code="EVT_LUNAR_SPECIAL",
        description="Ưu tiên số có tần suất lịch sử cao trên đúng đài quay hôm nay & dịp lịch âm.",
        weakness_note="Sự kiện lịch không tác động vật lý lên lồng cầu khí nén.",
    ),
    AgentMeta(
        agent_id="bot_martingale",
        display_name="Bot Gấp Thếp Rủi Ro",
        category="Minh họa Gấp Thếp & Vay Âm",
        sizing_rule="Khởi điểm 3đ (81k cb), cứ lỗ nhân đôi (×2 tới ×64) — thua hết tự vay vốn âm đánh tiếp",
        event_trigger_code="EVT_LOSS_STREAK",
        description="Dùng tín hiệu bảng đặc trưng, gấp đôi số điểm sau mỗi kỳ lỗ và tự vay vốn âm để gỡ.",
        weakness_note="Gấp thếp + vay vốn âm trên trò chơi EV âm làm nợ âm phình to rất nhanh khi gặp chuỗi thua.",
    ),
    AgentMeta(
        agent_id="bot_event_llm",
        display_name="Bot Sự Kiện Thời Sự (LLM)",
        category="AI LLM Tin Tức & Thời Tiết",
        sizing_rule="3% vốn (tăng ×1.3 khi có tin nóng & tăng hệ số gỡ khi lỗ/vay âm)",
        event_trigger_code="EXT_NEWS_RSS",
        description="Gemini đọc RSS báo chí, thời tiết Hà Nội, lịch âm và sự kiện bạn nhập để luôn chọn đủ Lô/Đề/3 càng.",
        weakness_note="Tin tức xã hội độc lập hoàn toàn với kết quả quay thưởng.",
    ),
    AgentMeta(
        agent_id="bot_v4_kelly",
        display_name="Bot Định Lượng v4 Bayes",
        category="Định Lượng E8 Tier-WOR",
        sizing_rule="Luôn đánh Top 5 hậu nghiệm E8 (3% vốn × hệ số gỡ khi thua/vay âm, không đứng ngoài)",
        event_trigger_code="EVT_STATION_ANOMALY",
        description="Dùng E8 Tier-WOR James-Stein luôn chọn Top 5 số hậu nghiệm cao nhất mỗi ngày cho cả Lô, Đề & 3 càng.",
        weakness_note="Khi bị ép giải ngân mọi ngày kể cả EV ≤ 0 và tăng vốn gỡ lỗ, rủi ro thua lỗ sẽ bộc lộ rõ.",
    ),
    AgentMeta(
        agent_id="bot_e0_random",
        display_name="Chuẩn Ngẫu Nhiên E0 (Tier-WOR)",
        category="Cột Mốc Đối Chiếu",
        sizing_rule="Đều tay 3% vốn (5 số ngẫu nhiên + tự vay âm & tăng vốn gỡ khi lỗ)",
        event_trigger_code="NONE",
        description="Chọn ngẫu nhiên chuẩn đều theo SHA-256 ngày quay để đối chiếu kỹ năng vs ăn may.",
        weakness_note="Kỳ vọng đúng bằng biên nền lý thuyết (−1% Lô 27k/99k, −5% Đề 1k/95k, −10% 3 càng 1k/900k).",
    ),
]


def _scores_to_probs(scores: np.ndarray, prior: float = EXACT_LOTO27_PRIOR, strength: float = 0.04) -> np.ndarray:
    """Convert raw heuristic rank scores into calibrated-scale probability vector around `prior`."""
    s = np.asarray(scores, dtype=np.float64)
    std = float(np.std(s))
    if std < 1e-9:
        return np.full(100, prior, dtype=np.float64)
    z = np.clip((s - float(np.mean(s))) / std, -3.0, 3.0)
    p = prior + strength * (z / 3.0)
    return np.clip(p, 0.02, 0.85)


# Official Arena payout & unit-stake constants (single source of truth)
ARENA_LO2_POINT_CB = 27_000.0          # Lô 2 số: 1 điểm = 27.000 cb
ARENA_LO2_WIN_PER_POINT_CB = 99_000.0  # Lô 2 số: trúng 1 nháy ăn 99.000 cb/điểm
ARENA_DE2_UNIT_CB = 1_000.0            # Đề 2 số: đơn vị cược 1.000 cb
ARENA_DE2_WIN_PER_UNIT_CB = 95_000.0   # Đề 2 số: 1.000 cb ăn 95.000 cb (1 ăn 95)
ARENA_DE3_UNIT_CB = 1_000.0            # 3 càng Đề: đơn vị cược 1.000 cb
ARENA_DE3_WIN_PER_UNIT_CB = 900_000.0  # 3 càng Đề: 1.000 cb ăn 900.000 cb (1 ăn 900)


def compute_lo2_recovery_multiplier(
    agent_id: str,
    current_cb: float,
    initial_cb: float,
    loss_streak: int,
) -> float:
    """
    Loss-chasing & negative-credit recovery multiplier for the Lô 2 số wallet.
    Bots NEVER stop when losing or when balance goes negative: they borrow virtual credit
    and scale bet sizes UP to try to recover losses.
    """
    streak = max(0, int(loss_streak))
    deficit_ratio = max(0.0, (initial_cb - float(current_cb)) / max(initial_cb, 1.0))
    if agent_id == "bot_martingale":
        mult = float(2.0 ** min(streak, 6))
        if current_cb < 0.0:
            mult *= 1.25
        return round(min(64.0, mult), 2)
    streak_boost = 1.0 + 0.25 * min(streak, 6)
    debt_boost = 1.0 + 0.30 * min(deficit_ratio, 4.0)
    return round(min(4.5, streak_boost * debt_boost), 2)


def compute_de2_stake(
    current_cb: float,
    initial_cb: float,
    loss_streak: int,
) -> tuple[float, float]:
    """
    Separate Đề 2 số wallet sizing (unit = 1.000 cb, payout 1k ăn 95k).
    Never stops at 0 cb; borrows negative credit and increases stake to chase losses.
    """
    base = max(ARENA_DE2_UNIT_CB, initial_cb * 0.01)  # 100.000 cb base
    streak = max(0, int(loss_streak))
    deficit_ratio = max(0.0, (initial_cb - float(current_cb)) / max(initial_cb, 1.0))
    if current_cb < initial_cb or streak >= 15:
        mult = min(5.0, round(1.0 + 0.25 * (streak // 15) + 0.30 * min(deficit_ratio, 4.0), 2))
    else:
        mult = min(2.0, round(current_cb / max(initial_cb, 1.0), 2))
    stake = float(max(1, int((base * mult) // ARENA_DE2_UNIT_CB)) * ARENA_DE2_UNIT_CB)
    return stake, mult


def compute_de3_stake(
    current_cb: float,
    initial_cb: float,
    loss_streak: int,
) -> tuple[float, float]:
    """
    Separate 3 càng Đề wallet sizing (unit = 1.000 cb, payout 1k ăn 900k).
    Never stops at 0 cb; borrows negative credit and increases stake to chase losses.
    """
    base = max(ARENA_DE3_UNIT_CB, initial_cb * 0.005)  # 50.000 cb base
    streak = max(0, int(loss_streak))
    deficit_ratio = max(0.0, (initial_cb - float(current_cb)) / max(initial_cb, 1.0))
    if current_cb < initial_cb or streak >= 30:
        mult = min(6.0, round(1.0 + 0.20 * (streak // 30) + 0.25 * min(deficit_ratio, 4.0), 2))
    else:
        mult = min(2.0, round(current_cb / max(initial_cb, 1.0), 2))
    stake = float(max(1, int((base * mult) // ARENA_DE3_UNIT_CB)) * ARENA_DE3_UNIT_CB)
    return stake, mult


def _format_recovery_suffix(current_cb: float, loss_streak: int, rec_mult: float) -> str:
    parts: list[str] = []
    if current_cb < 0.0:
        parts.append(f"Đang vay âm {current_cb:,.0f} cb")
    if loss_streak >= 1 and rec_mult > 1.05:
        parts.append(f"gỡ lỗ ×{rec_mult:.2f} (chuỗi thua {loss_streak} kỳ)")
    elif rec_mult > 1.05:
        parts.append(f"tăng vốn gỡ ×{rec_mult:.2f}")
    return (" [" + " · ".join(parts) + "]") if parts else ""


def _make_allocations(
    indices: np.ndarray,
    weights: np.ndarray,
    budget_cb: float,
    probs: np.ndarray,
    reasons: dict[int, str],
    is_surge: bool,
    event_tags: str,
    target_kind: str = "lo2_nhay",
) -> list[dict[str, Any]]:
    unit_cb = ARENA_LO2_POINT_CB if target_kind == "lo2_nhay" else ARENA_DE2_UNIT_CB
    if budget_cb < unit_cb or len(indices) == 0:
        return []
    w = np.clip(np.asarray(weights, dtype=np.float64), 1e-6, None)
    w /= w.sum()

    # Exact integer-unit apportionment (1 điểm Lô = 27.000 cb; Đề/3C = 1.000 cb)
    total_units = int(budget_cb // unit_cb)
    raw_units = total_units * w
    alloc_units = np.floor(raw_units).astype(np.int64)
    rem = total_units - int(alloc_units.sum())
    if rem > 0:
        frac = raw_units - alloc_units
        order = np.lexsort((np.arange(len(indices)), -w, -frac))
        for pos in order[:rem]:
            alloc_units[int(pos)] += 1

    allocs: list[dict[str, Any]] = []
    for k, u_cnt in zip(indices, alloc_units):
        if int(u_cnt) <= 0:
            continue
        k_int = int(k)
        amt = float(int(u_cnt) * unit_cb)
        allocs.append(
            {
                "target_kind": target_kind,
                "number_str": f"{k_int:02d}" if target_kind != "de3" else f"{k_int:03d}",
                "alloc_cb": amt,
                "points": int(u_cnt) if target_kind == "lo2_nhay" else 0,
                "prob_est": round(float(probs[k_int]), 6),
                "is_event_surge": 1 if is_surge else 0,
                "event_tags": event_tags,
                "reasoning": reasons.get(k_int, ""),
            }
        )
    return allocs


class ArenaBotCouncil:
    """Manages state and daily decision-making for all 11 Arena Bots (strictly causal <= t-1)."""

    def __init__(self, initial_cb: float = 10_000_000.0, payout_spec_lo2: PayoutSpec | None = None) -> None:
        self.initial_cb = float(initial_cb)
        self.payout_spec_lo2 = payout_spec_lo2 or PayoutSpec("lo2_nhay", 27.0, 99.0, "count", "near_fair:lo2_nhay")
        self.e4_trans = E4TransitionExpert(target="loto27", prior_strength=600.0, half_life_days=730.0)
        self.e8_count = E8CountWORExpert(target="lo2_nhay", half_life_days=730.0)
        self.e9_de3 = E9ThreeDigitBayesExpert(target="de3", half_life_days=1095.0)
        self.martingale_streak: int = 0

    def warmup(
        self,
        X: np.ndarray,
        y_loto_any: np.ndarray,
        y_lo2_count: np.ndarray,
        y_de3: np.ndarray,
        meta: pd.DataFrame,
        end_idx: int,
    ) -> None:
        self.martingale_streak = 0
        self.e4_trans.warmup(X, y_loto_any, meta, end_idx)
        self.e8_count.warmup(X, y_lo2_count, meta, end_idx)
        self.e9_de3.warmup(X, y_de3, meta, end_idx)

    def update_after_draw(
        self,
        y_loto_any_day: np.ndarray,
        y_lo2_count_day: np.ndarray,
        y_de3_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        martingale_pnl_cb: float | None = None,
    ) -> None:
        self.e4_trans.update_day(y_loto_any_day, meta_row, day_idx)
        self.e8_count.update_day(y_lo2_count_day, meta_row, day_idx)
        self.e9_de3.update_day(y_de3_day, meta_row, day_idx)
        if martingale_pnl_cb is not None:
            if martingale_pnl_cb < 0.0:
                self.martingale_streak = min(self.martingale_streak + 1, 12)
            elif martingale_pnl_cb > 0.0:
                self.martingale_streak = 0

    def decide_all_bots(
        self,
        X_day: np.ndarray,
        feat_idx: dict[str, int],
        meta_row: pd.Series,
        day_idx: int,
        bankrolls: dict[str, float],
        statuses: dict[str, str],
        events: list[DetectedEvent],
        bridge_streaks: list[tuple[str, str, int]],
        include_live_llm_bot: bool = False,
        router: GeminiRouter | None = None,
        lo2_loss_streaks: dict[str, int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Return per-bot dict:
          {
            "probs_loto27": np.ndarray (100,),
            "allocations": list[dict],
            "is_event_surge": bool,
            "event_tags": str,
            "de2_pick": str,
            "de3_pick": str,
            "recovery_mult": float,
            "loss_streak": int,
          }
        All 11 Bots ALWAYS predict and deploy active integer Lô points every draw;
        losing or negative-balance wallets borrow virtual credit and scale stakes UP to recover.
        """
        ev_map = {e.event_code: e for e in events}
        draw_date = str(meta_row["draw_date"])
        streaks_map = lo2_loss_streaks or {}
        out: dict[str, dict[str, Any]] = {}

        # Secondary target references (Đề 2 số & 3 càng Đề)
        p_de3 = self.e9_de3.predict_day(X_day, meta_row, day_idx)
        if float(np.ptp(p_de3)) < 1e-12:
            top_de3_num = f"{(day_idx * 7 + int(meta_row.get('weekday', 0))) % 10}{int(np.argmax(X_day[:, feat_idx['ewma_loto_fast']])):02d}"
        else:
            top_de3_num = f"{int(np.argmax(p_de3)):03d}"

        # Never stops at 0: borrows virtual negative credit & scales up to chase losses!
        def _sizing_context(aid: str, base_pct: float, min_picks: int = 5) -> tuple[float, float, int, str]:
            cur_cb = float(bankrolls.get(aid, self.initial_cb))
            st_len = int(streaks_map.get(aid, 0))
            rec_m = compute_lo2_recovery_multiplier(aid, cur_cb, self.initial_cb, st_len)
            # Anchor at initial_cb when losing/negative so bets scale UP instead of shrinking
            base_nav = max(self.initial_cb, cur_cb)
            raw_budget = base_nav * base_pct * rec_m
            # Cap single-day Lô budget to prevent runaway overflow over 365 days while clearly showing recovery surge
            max_cap = max(self.initial_cb * 0.25, base_nav * 0.18)
            budget = max(min_picks * ARENA_LO2_POINT_CB, min(raw_budget, max_cap))
            suffix = _format_recovery_suffix(cur_cb, st_len, rec_m)
            return budget, rec_m, st_len, suffix

        # 1. bot_lo_gan (Mean Reversion)
        gap_z = X_day[:, feat_idx["gap_zscore"]]
        gap_max_r = X_day[:, feat_idx["gap_max_ratio"]]
        gap_d = X_day[:, feat_idx["gap_loto"]]
        s_gan = 0.6 * gap_z + 0.4 * gap_max_r
        p_gan = _scores_to_probs(s_gan, strength=0.05)
        top5 = np.argsort(s_gan)[::-1][:5]
        surge = "EVT_EXTREME_GAP" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_lo_gan", 0.048 if surge else 0.03)
        reasons = {
            int(k): f"Gan {int(gap_d[k])} ngày (z={gap_z[k]:.1f}, {gap_max_r[k]*100:.0f}% kỷ lục).{suf}"
            for k in top5
        }
        out["bot_lo_gan"] = {
            "probs_loto27": p_gan,
            "allocations": _make_allocations(top5, np.ones(5), budget, p_gan, reasons, surge, "EVT_EXTREME_GAP" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_EXTREME_GAP" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{int(gap_d[top5[0]]) % 10}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 2. bot_bat_trend (Momentum / Hot-Hand)
        f7 = X_day[:, feat_idx["freq_loto_7"]]
        f14 = X_day[:, feat_idx["freq_loto_14"]]
        ewma = X_day[:, feat_idx["ewma_loto_fast"]]
        cnt7 = X_day[:, feat_idx["cnt_loto_7"]] * 7.0
        s_mom = 0.5 * f7 + 0.3 * f14 + 0.2 * ewma
        p_mom = _scores_to_probs(s_mom, strength=0.05)
        top5 = np.argsort(s_mom)[::-1][:5]
        surge = "EVT_HOT_STREAK" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_bat_trend", 0.052 if surge else 0.035)
        w_mom = np.maximum(0.1, s_mom[top5] - float(np.mean(s_mom)) + 0.1)
        reasons = {
            int(k): f"Đang chuỗi nóng: {int(round(cnt7[k]))} nháy/7 ngày (tần suất 14d={f14[k]*100:.0f}%).{suf}"
            for k in top5
        }
        out["bot_bat_trend"] = {
            "probs_loto27": p_mom,
            "allocations": _make_allocations(top5, w_mom, budget, p_mom, reasons, surge, "EVT_HOT_STREAK" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_HOT_STREAK" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{int(round(cnt7[top5[0]])) % 10}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 3. bot_nhay_kep (Repeat / Multi-Hit Event Bot)
        prev_cnt = X_day[:, feat_idx["prev_day_hit_count"]]
        prev_gdb = X_day[:, feat_idx["is_prev_gdb_hit"]]
        mir_prev = X_day[:, feat_idx["mirror_prev_hit"]]
        prev_g1 = X_day[:, feat_idx["is_prev_g1_hit"]]
        s_rep = 2.0 * (prev_cnt >= 2.0) + 1.2 * prev_cnt + 1.5 * prev_gdb + 0.8 * prev_g1 + 0.6 * mir_prev + 0.01 * ewma
        p_rep = _scores_to_probs(s_rep, strength=0.045)
        top5 = np.argsort(s_rep)[::-1][:5]
        surge = "EVT_MULTI_HIT_YESTERDAY" in ev_map
        has_3 = bool(np.any(prev_cnt >= 3.0))
        budget, rec_m, st_len, suf = _sizing_context("bot_nhay_kep", 0.05 if has_3 else (0.04 if surge else 0.025))
        reasons = {}
        for k in top5:
            ki = int(k)
            tags = []
            if prev_cnt[ki] >= 2:
                tags.append(f"hôm qua về {int(round(prev_cnt[ki]))} nháy")
            if prev_gdb[ki] > 0.5:
                tags.append("rơi từ G.ĐB")
            if prev_g1[ki] > 0.5:
                tags.append("rơi từ G.1")
            if mir_prev[ki] > 0.5:
                tags.append("số lộn kỳ trước")
            base_r = ("Ưu tiên rơi/nháy: " + ", ".join(tags) + ".") if tags else "Nhóm bám đà rơi kỳ trước."
            reasons[ki] = f"{base_r}{suf}"
        out["bot_nhay_kep"] = {
            "probs_loto27": p_rep,
            "allocations": _make_allocations(top5, np.maximum(0.2, s_rep[top5]), budget, p_rep, reasons, surge, "EVT_MULTI_HIT_YESTERDAY" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_MULTI_HIT_YESTERDAY" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{int(round(prev_cnt[top5[0]])) % 10}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 4. bot_cam_dau_duoi (Mute-Digit Event Bot)
        h_mute = X_day[:, feat_idx["head_mute_days"]]
        t_mute = X_day[:, feat_idx["tail_mute_days"]]
        h_cnt3 = X_day[:, feat_idx["head_cnt_3"]]
        t_cnt3 = X_day[:, feat_idx["tail_cnt_3"]]
        is_dbl = X_day[:, feat_idx["is_double"]]
        s_mute = 1.5 * (h_mute >= 2.0) + 1.5 * (t_mute >= 2.0) + 0.4 * h_mute + 0.4 * t_mute - 0.15 * (h_cnt3 + t_cnt3) + 0.3 * is_dbl
        p_mute = _scores_to_probs(s_mute, strength=0.045)
        top5 = np.argsort(s_mute)[::-1][:5]
        surge = "EVT_HEAD_TAIL_MUTE" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_cam_dau_duoi", 0.05 if surge else 0.015)
        reasons = {
            int(k): f"Đầu {int(k)//10} câm {int(h_mute[k])}d, đuôi {int(k)%10} câm {int(t_mute[k])}d.{suf}"
            for k in top5
        }
        out["bot_cam_dau_duoi"] = {
            "probs_loto27": p_mute,
            "allocations": _make_allocations(top5, np.ones(5), budget, p_mute, reasons, surge, "EVT_HEAD_TAIL_MUTE" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_HEAD_TAIL_MUTE" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{(int(top5[0]) // 10)}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 5. bot_bong_cham (Folk Numerology: Tổng / Chạm / Bóng Dương-Âm)
        f_bd = X_day[:, feat_idx["is_prev_gdb_bong_duong"]]
        f_ba = X_day[:, feat_idx["is_prev_gdb_bong_am"]]
        f_sum = X_day[:, feat_idx["matches_prev_gdb_sum"]]
        f_tch = X_day[:, feat_idx["matches_prev_gdb_touch"]]
        s_bc = 3.0 * f_bd + 2.5 * f_ba + 1.2 * f_sum + 0.6 * f_tch + 0.02 * gap_z
        p_bc = _scores_to_probs(s_bc, strength=0.04)
        top5 = np.argsort(s_bc)[::-1][:5]
        surge = "EVT_GDB_DOUBLE" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_bong_cham", 0.045 if surge else 0.03)
        reasons = {}
        for k in top5:
            ki = int(k)
            lbls = []
            if f_bd[ki] > 0.5:
                lbls.append("Bóng dương G.ĐB")
            if f_ba[ki] > 0.5:
                lbls.append("Bóng âm G.ĐB")
            if f_sum[ki] > 0.5:
                lbls.append("Trùng tổng G.ĐB")
            if f_tch[ki] > 0.5:
                lbls.append("Chạm G.ĐB")
            base_r = ("Quy tắc dân gian: " + ", ".join(lbls) + ".") if lbls else "Mở rộng dàn chạm G.ĐB."
            reasons[ki] = f"{base_r}{suf}"
        out["bot_bong_cham"] = {
            "probs_loto27": p_bc,
            "allocations": _make_allocations(top5, np.maximum(0.5, s_bc[top5]), budget, p_bc, reasons, surge, "EVT_GDB_DOUBLE" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_GDB_DOUBLE" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{(int(top5[0]) % 10)}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 6. bot_cau_lag1 (E4 Transition + Dynamic Bridge Streaks)
        p_e4 = self.e4_trans.predict_day(X_day, meta_row, day_idx)
        s_br = p_e4.copy()
        br_reasons: dict[int, str] = {}
        for bname, num_s, st_len_br in bridge_streaks[:4]:
            ki = int(num_s)
            s_br[ki] += 0.05 + 0.01 * st_len_br
            br_reasons[ki] = f"Cầu vị trí {bname} đang ăn thông {st_len_br} kỳ liên tiếp."
        top5 = np.argsort(s_br)[::-1][:5]
        surge = "EVT_BRIDGE_STREAK_3D" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_cau_lag1", 0.055 if surge else 0.035)
        reasons = {
            int(k): f"{br_reasons.get(int(k), f'Xác suất chuyển tiếp E4 Lag-1 = {p_e4[int(k)]*100:.2f}%.')}{suf}"
            for k in top5
        }
        out["bot_cau_lag1"] = {
            "probs_loto27": np.clip(s_br, 0.02, 0.85),
            "allocations": _make_allocations(top5, np.maximum(0.1, s_br[top5]), budget, s_br, reasons, surge, "EVT_BRIDGE_STREAK_3D" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_BRIDGE_STREAK_3D" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{top_de3_num[0]}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 7. bot_lich_dai (Calendar & Station Frequency)
        st100 = X_day[:, feat_idx["station_freq_loto_100"]]
        st30 = X_day[:, feat_idx["station_freq_loto_30"]]
        lag7 = X_day[:, feat_idx["lag7_hit"]]
        s_cal = 0.65 * st100 + 0.25 * st30 + 0.10 * lag7
        p_cal = _scores_to_probs(s_cal, strength=0.04)
        top5 = np.argsort(s_cal)[::-1][:5]
        surge = "EVT_LUNAR_SPECIAL" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_lich_dai", 0.045 if surge else 0.025)
        st_name = str(meta_row["station"])
        reasons = {
            int(k): f"Tần suất cao tại đài {st_name}: {st100[k]*100:.1f}% (100 kỳ đài).{suf}"
            for k in top5
        }
        out["bot_lich_dai"] = {
            "probs_loto27": p_cal,
            "allocations": _make_allocations(top5, np.ones(5), budget, p_cal, reasons, surge, "EVT_LUNAR_SPECIAL" if surge else ""),
            "is_event_surge": surge,
            "event_tags": "EVT_LUNAR_SPECIAL" if surge else "",
            "de2_pick": f"{int(top5[0]):02d}",
            "de3_pick": f"{int(meta_row.get('weekday', 0))}{int(top5[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 8. bot_martingale (Negative-Credit Martingale — doubles Lô points after every loss, never stops!)
        s_mart = 0.4 * gap_z + 0.4 * ewma + 0.2 * st100
        p_mart = _scores_to_probs(s_mart, strength=0.045)
        top3 = np.argsort(s_mart)[::-1][:3]
        mart_cb = float(bankrolls.get("bot_martingale", self.initial_cb))
        mart_st = max(self.martingale_streak, int(streaks_map.get("bot_martingale", 0)))
        rec_m = compute_lo2_recovery_multiplier("bot_martingale", mart_cb, self.initial_cb, mart_st)
        base_unit = 3.0 * ARENA_LO2_POINT_CB  # 81,000 cb base (1 điểm/số × 3 số)
        budget = max(base_unit, base_unit * rec_m)
        surge_m = mart_st >= 2 or mart_cb < 0.0
        debt_tag = f" · đang vay âm {mart_cb:,.0f} cb" if mart_cb < 0.0 else ""
        reasons = {
            int(k): f"Gấp thếp bậc {mart_st} (gỡ ×{rec_m:.2f} mức gốc sau {mart_st} kỳ lỗ{debt_tag})."
            for k in top3
        }
        out["bot_martingale"] = {
            "probs_loto27": p_mart,
            "allocations": _make_allocations(top3, np.ones(3), budget, p_mart, reasons, surge_m, f"MARTINGALE_STEP_{mart_st}" if surge_m else ""),
            "is_event_surge": surge_m,
            "event_tags": f"MARTINGALE_STEP_{mart_st}" if surge_m else "",
            "de2_pick": f"{int(top3[0]):02d}",
            "de3_pick": f"{top_de3_num[0]}{int(top3[0]):02d}",
            "recovery_mult": rec_m,
            "loss_streak": mart_st,
        }

        # 9. bot_event_llm (Live Gemini on commit; deterministic causal event extraction on historical replay — always active!)
        p_llm = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)
        llm_surge = any(e.source_kind in ("external_rss", "user_custom") for e in events)
        ev_dicts = [e.to_dict() for e in events]
        if include_live_llm_bot:
            active_router = router or GeminiRouter()
        else:
            active_router = GeminiRouter(root=None)
            active_router.api_key = ""  # strictly offline deterministic causal extraction during historical replay
        picks, model_used = generate_event_bot_picks_llm(
            active_router,
            draw_date=draw_date,
            station=st_name,
            events=ev_dicts,
        )
        budget, rec_m, st_len, suf = _sizing_context("bot_event_llm", 0.04 if llm_surge else 0.03)
        idxs = np.array([int(p["number"]) for p in picks], dtype=np.int32)
        wts = np.array([float(p["weight"]) for p in picks], dtype=np.float64)
        for p_item in picks:
            p_llm[int(p_item["number"])] = min(0.65, EXACT_LOTO27_PRIOR + 0.06 * float(p_item["weight"]) * 5.0)
        reasons_l = {int(p["number"]): f"[{model_used}] {p['reason']}{suf}" for p in picks}
        llm_allocs = _make_allocations(idxs, wts, budget, p_llm, reasons_l, llm_surge, "EXT_NEWS_RSS" if llm_surge else "EXT_LUNAR_DATE")
        llm_de2 = f"{int(idxs[0]):02d}" if len(idxs) > 0 else "00"
        out["bot_event_llm"] = {
            "probs_loto27": p_llm,
            "allocations": llm_allocs,
            "is_event_surge": llm_surge,
            "event_tags": "EXT_NEWS_RSS" if llm_surge else "EXT_LUNAR_DATE",
            "de2_pick": llm_de2,
            "de3_pick": f"{top_de3_num[0]}{llm_de2}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 10. bot_v4_kelly (Always-Active Quantitative E8 Tier-WOR Bayes — NEVER stands aside!)
        mu_e8 = self.e8_count.predict_day(X_day, meta_row, day_idx)  # expected count (sum=27)
        p_v4 = np.clip(1.0 - np.exp(-mu_e8 * (EXACT_LOTO27_PRIOR / EXACT_LO2_COUNT_MEAN)), 0.01, 0.95)
        surge_v4 = "EVT_STATION_ANOMALY" in ev_map
        budget, rec_m, st_len, suf = _sizing_context("bot_v4_kelly", 0.045 if surge_v4 else 0.03)
        # Check Kelly positive-EV picks first; ALWAYS fill up to Top 5 highest-posterior E8 numbers
        k_idx, _ = size_kelly_day(
            mu_e8,
            prior_prob=EXACT_LO2_COUNT_MEAN,
            spec=self.payout_spec_lo2,
            bankroll=max(self.initial_cb, float(bankrolls.get("bot_v4_kelly", self.initial_cb))),
            kelly_fraction=0.20,
            max_daily_risk=0.02,
            max_single_bet=0.01,
            max_bets_per_day=5,
            shrink_factor=0.50,
        )
        kelly_set = {int(x) for x in k_idx}
        e8_order = np.argsort(mu_e8)[::-1]
        top5_v4_list: list[int] = [int(x) for x in k_idx[:5]]
        for cand in e8_order:
            ci = int(cand)
            if ci not in top5_v4_list:
                top5_v4_list.append(ci)
            if len(top5_v4_list) >= 5:
                break
        top5_v4 = np.array(top5_v4_list[:5], dtype=np.int32)
        w_v4 = np.array(
            [max(0.1, float(mu_e8[k]) - EXACT_LO2_COUNT_MEAN + 0.05) * (1.35 if k in kelly_set else 1.0) for k in top5_v4],
            dtype=np.float64,
        )
        reasons_v4 = {
            int(k): (
                f"Top hậu nghiệm E8 Tier-WOR (dự báo {mu_e8[k]:.4f} nháy vs nền 0.2700"
                + (", vượt ngưỡng EV_LCB" if k in kelly_set else ", giải ngân liên tục không đứng ngoài")
                + f").{suf}"
            )
            for k in top5_v4
        }
        v4_tag = "EVT_STATION_ANOMALY" if surge_v4 else ("KELLY_EV_PASS" if kelly_set else "ALWAYS_PLAY_E8")
        v4_allocs = _make_allocations(top5_v4, w_v4, budget, p_v4, reasons_v4, surge_v4, v4_tag)
        v4_top_de2 = f"{int(top5_v4[0]):02d}"
        out["bot_v4_kelly"] = {
            "probs_loto27": p_v4,
            "allocations": v4_allocs,
            "is_event_surge": surge_v4,
            "event_tags": v4_tag,
            "de2_pick": v4_top_de2,
            "de3_pick": f"{top_de3_num[0]}{v4_top_de2}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        # 11. bot_e0_random (Exact Tier-WOR Uniform Dice Benchmark — always active + negative credit recovery)
        seed_int = int(hashlib.sha256(f"e0_bench_{draw_date}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed_int)
        rand5 = rng.choice(100, size=5, replace=False)
        p_e0 = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)
        budget, rec_m, st_len, suf = _sizing_context("bot_e0_random", 0.03)
        reasons_e0 = {int(k): f"Chọn ngẫu nhiên chuẩn đều (mốc đối chiếu E0 Tier-WOR).{suf}" for k in rand5}
        e0_de2 = f"{int(rand5[0]):02d}"
        out["bot_e0_random"] = {
            "probs_loto27": p_e0,
            "allocations": _make_allocations(rand5, np.ones(5), budget, p_e0, reasons_e0, False, ""),
            "is_event_surge": False,
            "event_tags": "",
            "de2_pick": e0_de2,
            "de3_pick": f"{int(rng.integers(0, 10))}{e0_de2}",
            "recovery_mult": rec_m,
            "loss_streak": st_len,
        }

        return out


# ---------------------------------------------------------------------------
# Full 27-Prize Next-Draw Predicted Board Synthesis (Strict XSMB Tier-WOR)
# ---------------------------------------------------------------------------

_XSMB_TIER_LAYOUT: list[tuple[str, int, int]] = [
    # (tier_key, count, digit_width)
    ("gdb", 1, 5),
    ("g1", 1, 5),
    ("g2", 2, 5),
    ("g3", 6, 5),
    ("g4", 4, 4),
    ("g5", 6, 4),
    ("g6", 3, 3),
    ("g7", 4, 2),
]


def _compute_heads_table(prizes: dict[str, list[str]]) -> dict[str, list[str]]:
    heads: dict[str, list[str]] = {str(d): [] for d in range(10)}
    for key, _, _ in _XSMB_TIER_LAYOUT:
        for val in prizes[key]:
            last2 = str(val)[-2:].zfill(2)
            heads[last2[0]].append(last2[1])
    for h in heads:
        heads[h].sort()
    return heads


def synthesize_predicted_27_board(
    agent_id: str,
    draw_date: str,
    station: str,
    probs_loto27: np.ndarray,
    allocations: list[dict[str, Any]],
    de2_pick: str,
    de3_pick: str,
    status: str = "ACTIVE",
) -> dict[str, Any]:
    """
    Synthesize a complete, deterministic, strictly causal 27-prize XSMB predicted board
    for a single AI Bot:
      - Respects exact XSMB digit widths (5/5/5/5/4/4/3/2) & Tier-WOR uniqueness inside each tier.
      - Guarantees G.ĐB ends with de3_pick (whose last 2 digits match de2_pick).
      - Embeds the bot's top Lô picks prominently in G.7 / G.1 / G.2 / G.6 so the predicted
        board is 100% faithful to that bot's strategy and allocations.
    """
    seed = int(hashlib.sha256(f"board_v51|{draw_date}|{agent_id}|{station}".encode("utf-8")).hexdigest()[:12], 16)
    rng = np.random.default_rng(seed)

    de2_clean = str(de2_pick).zfill(2)[-2:]
    de3_clean = str(de3_pick).zfill(3)[-3:]
    if de3_clean[-2:] != de2_clean:
        de3_clean = f"{de3_clean[0]}{de2_clean}"

    # Sharp sampling weights derived strictly from this bot's causal probability vector
    p_vec = np.asarray(probs_loto27, dtype=np.float64)
    p_vec = np.clip(np.nan_to_num(p_vec, nan=EXACT_LOTO27_PRIOR), 1e-4, 0.99)
    # Emphasize differences between bots while still allowing realistic full-board spread
    weights = np.power(p_vec / float(np.mean(p_vec)), 3.0)
    weights = weights / float(np.sum(weights))

    # Extract ordered unique Lô picks (active allocations if any, else top-5 from probs for forecast)
    active_lo2 = [str(al["number_str"]).zfill(2)[-2:] for al in allocations]
    seen_p: set[str] = set()
    ordered_active: list[str] = []
    for x in active_lo2:
        if x not in seen_p:
            seen_p.add(x)
            ordered_active.append(x)

    if ordered_active:
        anchor_picks = list(ordered_active)
    else:
        top_idx = np.argsort(p_vec)[::-1][:5]
        anchor_picks = [f"{int(i):02d}" for i in top_idx]

    def _pad_prize(last2: str, width: int, forced_hundreds: str | None = None) -> str:
        if width == 2:
            return last2
        if width == 3:
            h = forced_hundreds if forced_hundreds is not None else str(int(rng.integers(0, 10)))
            return f"{h}{last2}"
        prefix_len = width - (3 if forced_hundreds is not None else 2)
        prefix = "".join(str(int(d)) for d in rng.integers(0, 10, size=prefix_len))
        if forced_hundreds is not None:
            return f"{prefix}{forced_hundreds}{last2}"
        return f"{prefix}{last2}"

    def _sample_tier_last2(count: int, prefilled: list[str], avoid_heavy: set[str]) -> list[str]:
        chosen: list[str] = []
        used_in_tier: set[str] = set()
        for pf in prefilled:
            if len(chosen) < count and pf not in used_in_tier:
                chosen.append(pf)
                used_in_tier.add(pf)
        while len(chosen) < count:
            # Slightly damp already-used numbers across other tiers so unique count ~23–25 like real XSMB
            w_adj = weights.copy()
            for u in used_in_tier:
                w_adj[int(u)] = 0.0
            for prev in avoid_heavy:
                w_adj[int(prev)] *= 0.28
            s = float(np.sum(w_adj))
            if s <= 0.0:
                rem = [i for i in range(100) if f"{i:02d}" not in used_in_tier]
                pick_i = int(rng.choice(rem))
            else:
                pick_i = int(rng.choice(100, p=w_adj / s))
            cand = f"{pick_i:02d}"
            chosen.append(cand)
            used_in_tier.add(cand)
        return chosen

    # Distribute anchor picks authentically across G.7 (first 3), G.1 (pick 4 or 1), G.6 (pick 5)
    prizes: dict[str, list[str]] = {}
    used_global: set[str] = {de2_clean}

    prizes["gdb"] = [_pad_prize(de2_clean, 5, forced_hundreds=de3_clean[0])]

    g7_pre = anchor_picks[:3]
    g7_last2 = _sample_tier_last2(4, g7_pre, used_global)
    used_global.update(g7_last2)

    g1_pre = [anchor_picks[3]] if len(anchor_picks) >= 4 else ([anchor_picks[0]] if anchor_picks and anchor_picks[0] != de2_clean else [])
    g1_last2 = _sample_tier_last2(1, g1_pre, used_global)
    used_global.update(g1_last2)
    prizes["g1"] = [_pad_prize(g1_last2[0], 5)]

    g2_pre = [anchor_picks[4]] if len(anchor_picks) >= 5 else []
    g2_last2 = _sample_tier_last2(2, g2_pre, used_global)
    used_global.update(g2_last2)
    prizes["g2"] = [_pad_prize(x, 5) for x in g2_last2]

    g3_last2 = _sample_tier_last2(6, [], used_global)
    used_global.update(g3_last2)
    prizes["g3"] = [_pad_prize(x, 5) for x in g3_last2]

    g4_last2 = _sample_tier_last2(4, [], used_global)
    used_global.update(g4_last2)
    prizes["g4"] = [_pad_prize(x, 4) for x in g4_last2]

    g5_last2 = _sample_tier_last2(6, [], used_global)
    used_global.update(g5_last2)
    prizes["g5"] = [_pad_prize(x, 4) for x in g5_last2]

    g6_last2 = _sample_tier_last2(3, [], used_global)
    used_global.update(g6_last2)
    prizes["g6"] = [_pad_prize(x, 3) for x in g6_last2]

    prizes["g7"] = g7_last2

    heads_table = _compute_heads_table(prizes)
    highlighted = list(ordered_active)

    total_cb = sum(float(al["alloc_cb"]) for al in allocations)
    total_pts = int(round(total_cb / ARENA_LO2_POINT_CB))
    nums_str = ", ".join(ordered_active)
    if status == "DEBT":
        summary_note = (
            f"Đang VAY VỐN ÂM & tăng điểm gỡ lỗ — giải ngân {total_pts} điểm ({total_cb:,.0f} cb) vào "
            f"{len(ordered_active)} số Lô ({nums_str}) · Đề {de2_clean} · 3 càng {de3_clean}."
        )
    elif allocations:
        summary_note = (
            f"Giải ngân {total_pts} điểm ({total_cb:,.0f} cb) vào {len(ordered_active)} số Lô ({nums_str}) · "
            f"Đề {de2_clean} · 3 càng {de3_clean}."
        )
    else:
        summary_note = f"Bảng dự đoán tham chiếu 27 giải (Đề {de2_clean}, 3 càng {de3_clean})."

    return {
        "agent_id": agent_id,
        "draw_date": draw_date,
        "station": station,
        "prizes": prizes,
        "heads_table": heads_table,
        "highlighted_lo2": highlighted,
        "summary_note": summary_note,
    }


def synthesize_consensus_board(
    draw_date: str,
    station: str,
    decisions: dict[str, dict[str, Any]],
    bankrolls: dict[str, float],
    statuses: dict[str, str],
) -> dict[str, Any]:
    """
    Build the composite 'Hội đồng AI Tổng hợp' 27-prize predicted board combining active
    bots weighted by NAV & pick consensus.
    """
    vote_counts = np.zeros(100, dtype=np.float64)
    prob_blend = np.zeros(100, dtype=np.float64)
    total_w = 0.0
    de2_votes: dict[str, float] = {}
    de3_votes: dict[str, float] = {}

    for am in AGENT_CATALOG:
        aid = am.agent_id
        dec = decisions.get(aid)
        if not dec:
            continue
        w = max(0.25, float(bankrolls.get(aid, 10_000_000.0)) / 10_000_000.0)
        prob_blend += w * np.asarray(dec["probs_loto27"], dtype=np.float64)
        total_w += w
        for al in dec.get("allocations", []):
            n = int(al["number_str"])
            vote_counts[n] += 1.0 + 0.35 * w
        d2 = str(dec.get("de2_pick", "00")).zfill(2)[-2:]
        d3 = str(dec.get("de3_pick", "000")).zfill(3)[-3:]
        de2_votes[d2] = de2_votes.get(d2, 0.0) + w
        de3_votes[d3] = de3_votes.get(d3, 0.0) + w

    if total_w > 0:
        prob_blend /= total_w
    else:
        prob_blend = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)

    # Combine consensus vote counts and probability blend
    combined = prob_blend + 0.04 * vote_counts
    top5_idx = np.argsort(combined)[::-1][:5]
    top_de2 = max(de2_votes.items(), key=lambda kv: kv[1])[0] if de2_votes else f"{int(top5_idx[0]):02d}"
    matching_de3 = [(k, v) for k, v in de3_votes.items() if k.endswith(top_de2)]
    if matching_de3:
        top_de3 = max(matching_de3, key=lambda kv: kv[1])[0]
    else:
        top_de3 = f"{int(top5_idx[0]) % 10}{top_de2}"

    pseudo_allocs = [
        {
            "number_str": f"{int(idx):02d}",
            "alloc_cb": 0.0,
            "prob_est": float(prob_blend[int(idx)]),
            "reasoning": f"Đồng thuận cao từ hội đồng AI ({int(vote_counts[int(idx)])} điểm bầu).",
        }
        for idx in top5_idx
    ]
    board = synthesize_predicted_27_board(
        agent_id="consensus_top_ai",
        draw_date=draw_date,
        station=station,
        probs_loto27=combined,
        allocations=pseudo_allocs,
        de2_pick=top_de2,
        de3_pick=top_de3,
        status="ACTIVE",
    )
    nums_str = ", ".join(f"{int(i):02d}" for i in top5_idx)
    board["summary_note"] = (
        f"Bảng tổng hợp đồng thuận 11 AI Bot (trọng số theo NAV & số Bot trùng). "
        f"5 số đồng thuận nhất: {nums_str} · Đề đồng thuận: {top_de2} (3C {top_de3})."
    )
    return board
