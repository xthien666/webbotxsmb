"""19 Arena AI Bots: 11 Core Quantitative/Event Bots + 7 YouTube Channel Hybrid Bots + 1 Controlled Self-Learning Meta-Bandit Bot."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN
from src.analysis.pair_bridge_scan import BONG_DUONG
from src.arena.events_detector import DetectedEvent
from src.arena.llm_service import GeminiRouter, generate_event_bot_picks_llm
from src.arena.youtube_rag import generate_youtube_bot_picks_rag
from src.data.schema import EXACT_LOTO27_PRIOR, WEEKDAY_VI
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
    # --- 7 YouTube Channel Hybrid AI Bots (Layer 1: 365d Causal Channel Rules + Layer 2: Live Gemini Few-Shot RAG) ---
    AgentMeta(
        agent_id="bot_yt_hoangminhbac",
        display_name="YT: Hoàng Minh Bắc",
        category="YouTube Hybrid (Ma Trận & Khung 1:3:6)",
        sizing_rule="Song thủ nghiêng kết (60/40) + Lô khung 3N tỷ lệ 1:3:6 · giảm cuối tuần · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_HEAD_TAIL_MUTE",
        description="Mô phỏng @HoangMinhBackenhmoi: Ma trận Chạm-Tổng/Đầu-Đuôi, bộ Đề 8 số bóng dương ±5, song thủ AB-BA nghiêng con kết & Lô khung 3N vốn 1:3:6 (Live Few-Shot RAG Gemini).",
        weakness_note="Ma trận mod 10 & khung 1:3:6 khuếch đại biên độ lãi/lỗ khi gặp dây gãy 3 kỳ trên quá trình ngẫu nhiên độc lập.",
    ),
    AgentMeta(
        agent_id="bot_yt_nhatquang",
        display_name="YT: Nhật Quang XSMB",
        category="YouTube Hybrid (Lê Đôi/Đơn/Kết & Đào)",
        sizing_rule="Chia đều vốn 5 mũi (lê đôi AB-BA, lê đơn, lê kết, đào bóng dương/kép) + tự vay âm gỡ lỗ",
        event_trigger_code="EVT_MULTI_HIT_YESTERDAY",
        description="Mô phỏng @nhatquangxsmb6789: 4 hạng mục gọn (lê đôi, lê đơn, lê kết, quả đào bóng dương/kép), chia đều vốn 'không bỏ hết trứng vào một giỏ' (Live Few-Shot RAG Gemini).",
        weakness_note="Phân tán vốn đều giảm biến động từng kỳ nhưng không cải thiện kỳ vọng EV âm dài hạn.",
    ),
    AgentMeta(
        agent_id="bot_yt_huynhduc",
        display_name="YT: SC Huỳnh Đức",
        category="YouTube Hybrid (Cầu 3T & Khung 3N)",
        sizing_rule="Phễu 3T (8→4→2→1) + Lô/Đề khung 3N bọc lót + né cụm 49-53/13-31/29-92 · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_BRIDGE_STREAK_3D",
        description="Mô phỏng @SCHUYNHDUC1: Cầu Đề 3T liền kề phễu 4 tầng, bọc lót Lô/Đề khung 3 ngày chống cầu ảo, tránh cụm số khó & ghép xiên mũi tên chéo (Live Few-Shot RAG Gemini).",
        weakness_note="Cầu thông 3–4 ngày và quy tắc né cụm số khó không thay đổi xác suất lồng cầu 23.82%.",
    ),
    AgentMeta(
        agent_id="bot_yt_duybao",
        display_name="YT: SC Duy Bảo",
        category="YouTube Hybrid (Tần Suất 30d & Đề 2 Cành)",
        sizing_rule="Lô khung 3N + Lô kết lọc tần suất 30 ngày + Đề bệt chạm đầu tuần & 2 cành · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_HOT_STREAK",
        description="Mô phỏng @DuyBao2905: Lô khung 3 ngày kèm Lô kết có nhịp tần suất 30 ngày đều, Xiên 2, Đề bệt chạm đầu tuần & Cầu Đề 2 cành trăm×đơn vị (Live Few-Shot RAG Gemini).",
        weakness_note="Tần suất 30 ngày đẹp trong quá khứ không bảo chứng nhịp nổ tương lai.",
    ),
    AgentMeta(
        agent_id="bot_yt_manhquan",
        display_name="YT: SC Mạnh Quân",
        category="YouTube Hybrid (2 Chính + 2 Lộn & Rơi)",
        sizing_rule="2 Lô chính (nặng tay) + 2 Lô phụ lộn đảo + 1 Lô rơi + Đề chạm bóng dương · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_GDB_DOUBLE",
        description="Mô phỏng @SCMANHQUAN: 2 con lô chính + 2 con lộn đảo chống lộn cầu + 1 con lô rơi chủ lực & Đề tịnh tiến chạm bóng dương/cảnh báo kép (Live Few-Shot RAG Gemini).",
        weakness_note="Đánh bọc lộn giúp tăng tỷ lệ có nháy nhẹ nhưng làm loãng lợi nhuận ròng khi chỉ về con phụ.",
    ),
    AgentMeta(
        agent_id="bot_yt_thuyentruong68",
        display_name="YT: Thuyền Trưởng 68",
        category="YouTube Hybrid (Rơi 3 Nháy & Bạc Nhớ)",
        sizing_rule="3 mũi lô (Lô rơi 2-3 nháy · Bạc nhớ E4 chính/lót · Lô cặp bổ sung) · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_MULTI_HIT_YESTERDAY",
        description="Mô phỏng @THUYENTRUONGSO686SC: Chuyên 3 mũi lô rõ rệt — Lô rơi từ số nổ >=2-3 nháy, Lô Bạc Nhớ chuyển tiếp chính/lót & Lô cặp bổ sung (Live Few-Shot RAG Gemini).",
        weakness_note="Kiểm định 21 năm (A2) cho thấy bạc nhớ lag-1 và rơi nhiều nháy đều ngang phân phối nền.",
    ),
    AgentMeta(
        agent_id="bot_yt_kinhnghiem",
        display_name="YT: Kinh Nghiệm Soi Cầu",
        category="YouTube Hybrid (Ghép Vị Trí & Khung 2N)",
        sizing_rule="Cầu ghép vị trí thông 3-4N + tần suất 30 ngày + Lô khung 2 ngày (1:2.5) · tự vay âm gỡ lỗ",
        event_trigger_code="EVT_BRIDGE_STREAK_3D",
        description="Mô phỏng @kinhnghiệmsoicầu-p7u: Cầu ghép vị trí giải ăn thông 3–4 ngày kết hợp lọc tần suất 30 ngày và Lô khung 2 ngày gọn gàng (Live Few-Shot RAG Gemini).",
        weakness_note="Quét 11.449 cầu vị trí (107×107) dưới BH-FDR xác nhận 0/11.449 cầu bền vững ngoài mẫu.",
    ),
    AgentMeta(
        agent_id="bot_meta_adaptive",
        display_name="Bot Tự Học Thích Nghi (Meta-Bandit)",
        category="Tự Học Có Kiểm Soát (Online Bandit)",
        sizing_rule="Điều chỉnh trọng số 18 Bot theo hiệu suất thực tế & chế độ sự kiện (shrinkage về E0) · tự vay âm gỡ lỗ",
        event_trigger_code="META_ADAPTIVE",
        description="Tự rút kinh nghiệm sau mỗi kỳ xổ (chỉ dùng dữ liệu <= t-1): cập nhật điểm EWMA của 18 Bot theo bối cảnh sự kiện để tổng hợp Top 5 Lô, Đề, 3 càng, Dàn Đề & Xiên.",
        weakness_note="Kể cả học thích nghi có kiểm soát (shrinkage) vẫn bị Trọng tài v3 kiểm định p-value trước rủi ro hồi quy về trung bình.",
    ),
    AgentMeta(
        agent_id="bot_meta_v2all",
        display_name="Bot Tự Học v2All (Ngày Thắng & Sự Kiện)",
        category="Tự Học v2All · 5 Ví & Sự Kiện Thắng",
        sizing_rule="Học riêng từng ví (Lô/Đề/3C/Dàn/Xiên) từ các ngày thắng lãi cao & sự kiện EVT_* của 19 Bot (shrinkage) · tự vay âm gỡ lỗ",
        event_trigger_code="META_V2ALL",
        description="Phiên bản tự học v2All (độc lập với Bot #19): ghi sổ tay mọi ngày thắng lãi lớn của 19 Bot trên đủ 5 loại cược (Lô, Đề, 3 càng, Dàn Đề, Xiên 2/3), học mối liên hệ giữa cách soi cầu & sự kiện EVT_* tại ngày thắng (chỉ dùng dữ liệu <= t-1).",
        weakness_note="Học từ ngày thắng lãi lớn có rủi ro chạy theo phương sai (overfitting đuôi phải); mọi kết quả vẫn bị Trọng tài v3 kiểm định p-value chặt chẽ.",
    ),
]


_YT_FRAME_AGENT_TO_KEY: dict[str, str] = {
    "bot_yt_hoangminhbac": "hoang_minh_bac",
    "bot_yt_huynhduc": "sc_huynh_duc",
    "bot_yt_duybao": "sc_duy_bao",
    "bot_yt_kinhnghiem": "kinh_nghiem_soi_cau",
}
_YT_KEY_TO_FRAME_AGENT: dict[str, str] = {v: k for k, v in _YT_FRAME_AGENT_TO_KEY.items()}


def _mirror_num(k: int) -> int:
    return (k % 10) * 10 + (k // 10)


def _expand_bo_de_ints(base_num: int) -> list[int]:
    """Expand 2-digit integer into its full Bóng Dương (±5) 4-to-8-number Đề group."""
    a, b = base_num // 10, base_num % 10
    ab, bb = int(BONG_DUONG[a]), int(BONG_DUONG[b])
    return sorted(
        {
            a * 10 + b,
            b * 10 + a,
            a * 10 + bb,
            bb * 10 + a,
            ab * 10 + b,
            b * 10 + ab,
            ab * 10 + bb,
            bb * 10 + ab,
        }
    )


_BAD_CLUSTER_HUYNHDUC = {49, 53, 13, 31, 29, 92}


def _scores_to_probs(scores: np.ndarray, prior: float = EXACT_LOTO27_PRIOR, strength: float = 0.04) -> np.ndarray:
    """Convert raw heuristic rank scores into calibrated-scale probability vector around `prior`."""
    s = np.asarray(scores, dtype=np.float64)
    std = float(np.std(s))
    if std < 1e-9:
        return np.full(100, prior, dtype=np.float64)
    z = np.clip((s - float(np.mean(s))) / std, -3.0, 3.0)
    p = prior + strength * (z / 3.0)
    return np.clip(p, 0.02, 0.85)


# Official Arena payout & unit-stake constants (single source of truth across ALL 5 targets)
ARENA_LO2_POINT_CB = 27_000.0            # Lô 2 số: 1 điểm = 27.000 cb
ARENA_LO2_WIN_PER_POINT_CB = 99_000.0    # Lô 2 số: trúng 1 nháy ăn 99.000 cb/điểm
ARENA_DE2_UNIT_CB = 1_000.0              # Đề 2 số: đơn vị cược 1.000 cb
ARENA_DE2_WIN_PER_UNIT_CB = 95_000.0     # Đề 2 số: 1.000 cb ăn 95.000 cb (1 ăn 95)
ARENA_DE3_UNIT_CB = 1_000.0              # 3 càng Đề: đơn vị cược 1.000 cb
ARENA_DE3_WIN_PER_UNIT_CB = 900_000.0    # 3 càng Đề: 1.000 cb ăn 900.000 cb (1 ăn 900)
ARENA_DE_DAN_UNIT_CB = 1_000.0           # Dàn Đề 8-20 số: đơn vị 1.000 cb/số
ARENA_DE_DAN_WIN_PER_UNIT_CB = 95_000.0  # Dàn Đề: số trúng G.ĐB ăn 95.000 cb/1k (1 ăn 95)
ARENA_XIEN_UNIT_CB = 1_000.0             # Xiên 2 & Xiên 3: đơn vị 1.000 cb/vé
ARENA_XIEN2_WIN_PER_UNIT_CB = 17_000.0   # Xiên 2: 1.000 cb ăn 17.000 cb (1 ăn 17)
ARENA_XIEN3_WIN_PER_UNIT_CB = 65_000.0   # Xiên 3: 1.000 cb ăn 65.000 cb (1 ăn 65)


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


def compute_de_dan_stake(
    current_cb: float,
    initial_cb: float,
    loss_streak: int,
    n_numbers: int,
) -> tuple[float, float, float]:
    """
    Separate Dàn Đề 8–20 số wallet sizing (unit = 1.000 cb/số, trúng ăn 95× mức đặt số đó).
    Returns (per_number_stake_cb, total_stake_cb, mult). Never stops at 0 cb; borrows negative credit.
    """
    n_cnt = max(1, int(n_numbers))
    base_total = max(n_cnt * ARENA_DE_DAN_UNIT_CB, initial_cb * 0.024)  # ~240.000 cb base across the dàn
    streak = max(0, int(loss_streak))
    deficit_ratio = max(0.0, (initial_cb - float(current_cb)) / max(initial_cb, 1.0))
    if current_cb < initial_cb or streak >= 4:
        mult = min(4.5, round(1.0 + 0.20 * min(streak // 4, 5) + 0.30 * min(deficit_ratio, 4.0), 2))
    else:
        mult = min(2.0, round(current_cb / max(initial_cb, 1.0), 2))
    per_num_units = max(1, int(((base_total * mult) / n_cnt) // ARENA_DE_DAN_UNIT_CB))
    per_num_cb = float(per_num_units * ARENA_DE_DAN_UNIT_CB)
    return per_num_cb, float(per_num_cb * n_cnt), mult


def compute_xien_stake(
    current_cb: float,
    initial_cb: float,
    loss_streak: int,
    n_tickets: int,
) -> tuple[float, float]:
    """
    Separate Xiên 2 (1k ăn 17k) & Xiên 3 (1k ăn 65k) wallet sizing.
    Returns (total_budget_cb, mult). Never stops at 0 cb; borrows negative credit & scales up.
    """
    n_t = max(1, int(n_tickets))
    base_total = max(n_t * ARENA_XIEN_UNIT_CB, initial_cb * 0.016)  # ~160.000 cb base
    streak = max(0, int(loss_streak))
    deficit_ratio = max(0.0, (initial_cb - float(current_cb)) / max(initial_cb, 1.0))
    if current_cb < initial_cb or streak >= 5:
        mult = min(4.5, round(1.0 + 0.22 * min(streak // 5, 5) + 0.30 * min(deficit_ratio, 4.0), 2))
    else:
        mult = min(2.0, round(current_cb / max(initial_cb, 1.0), 2))
    total_units = max(n_t, int((base_total * mult) // ARENA_XIEN_UNIT_CB))
    return float(total_units * ARENA_XIEN_UNIT_CB), mult


def build_bot_de_dan_and_xien(
    agent_id: str,
    dec: dict[str, Any],
    prev_gdb_num: int,
    wd_val: int,
) -> tuple[list[str], str, list[dict[str, Any]]]:
    """
    Construct authentic, channel-faithful Dàn Đề (8–20 unique 2-digit numbers) and
    Xiên 2 + Xiên 3 tickets from each bot's strictly causal decision `dec`.
    """
    probs = np.asarray(dec["probs_loto27"], dtype=np.float64)
    de2_int = int(str(dec.get("de2_pick", "00")).zfill(2)[-2:])
    lo_nums = [str(al["number_str"]).zfill(2)[-2:] for al in dec.get("allocations", [])]
    lo_uniq: list[str] = []
    for n in lo_nums:
        if n not in lo_uniq:
            lo_uniq.append(n)
    if len(lo_uniq) < 4:
        for k in np.argsort(probs)[::-1]:
            s = f"{int(k):02d}"
            if s not in lo_uniq:
                lo_uniq.append(s)
            if len(lo_uniq) >= 5:
                break

    bo_de_main = _expand_bo_de_ints(de2_int)
    bo_de_prev = _expand_bo_de_ints(prev_gdb_num)
    ranked_ints = [int(k) for k in np.argsort(probs)[::-1]]

    def _fill_dan(seed_ints: list[int], target_len: int, avoid: set[int] | None = None) -> list[str]:
        avoid_set = avoid or set()
        out_i: list[int] = []
        seen: set[int] = set()
        for x in seed_ints + bo_de_main + bo_de_prev + ranked_ints:
            xi = int(x) % 100
            if xi in seen or xi in avoid_set:
                continue
            seen.add(xi)
            out_i.append(xi)
            if len(out_i) >= target_len:
                break
        return [f"{x:02d}" for x in out_i]

    # --- 1. Dàn Đề 8–20 số theo đúng phong cách từng Bot / Kênh ---
    if agent_id == "bot_yt_hoangminhbac":
        dan_nums = _fill_dan(bo_de_main + bo_de_prev, 16)
        dan_label = f"2 bộ bóng dương ±5 ({len(dan_nums)} số · Hoàng Minh Bắc)"
    elif agent_id == "bot_yt_nhatquang":
        doubles = [d * 11 for d in range(10)]
        seed_nq = bo_de_main + (doubles[:4] if prev_gdb_num % 11 == 0 else bo_de_prev[:4])
        dan_nums = _fill_dan(seed_nq, 10)
        dan_label = f"Quả đào bộ bóng dương & kép ({len(dan_nums)} số · Nhật Quang)"
    elif agent_id == "bot_yt_huynhduc":
        dan_nums = _fill_dan(bo_de_main + bo_de_prev, 8, avoid=_BAD_CLUSTER_HUYNHDUC)
        dan_label = f"Phễu Bát thủ đào 3T ({len(dan_nums)} số · né cụm 49-53/13-31/29-92)"
    elif agent_id == "bot_yt_duybao":
        cham_d = prev_gdb_num % 10 if wd_val <= 1 else de2_int // 10
        cham_list = [k for k in ranked_ints if (k // 10 == cham_d or k % 10 == cham_d)][:12]
        dan_nums = _fill_dan([de2_int] + cham_list, 12)
        dan_label = f"Đề bệt chạm {cham_d} & 2 cành ({len(dan_nums)} số · SC Duy Bảo)"
    elif agent_id == "bot_yt_manhquan":
        bd_d = int(BONG_DUONG[prev_gdb_num % 10])
        cham_bd = [k for k in ranked_ints if (k // 10 == bd_d or k % 10 == bd_d)][:14]
        dan_nums = _fill_dan([de2_int] + bo_de_main + cham_bd, 14)
        dan_label = f"Đề tịnh tiến chạm bóng {bd_d} ({len(dan_nums)} số · SC Mạnh Quân)"
    elif agent_id == "bot_yt_thuyentruong68":
        dan_nums = _fill_dan([de2_int] + bo_de_main + ranked_ints[:10], 10)
        dan_label = f"Dàn Đề Bạc Nhớ ({len(dan_nums)} số · Thuyền Trưởng 68)"
    elif agent_id == "bot_yt_kinhnghiem":
        dan_nums = _fill_dan([de2_int] + [int(x) for x in lo_uniq] + bo_de_main, 10)
        dan_label = f"Dàn Đề Cầu Vị Trí ({len(dan_nums)} số · Kinh Nghiệm Soi Cầu)"
    elif agent_id == "bot_bong_cham":
        psum = (prev_gdb_num // 10 + prev_gdb_num % 10) % 10
        sum_list = [k for k in range(100) if (k // 10 + k % 10) % 10 == psum]
        dan_nums = _fill_dan(bo_de_main + sum_list, 18)
        dan_label = f"Dàn Tổng {psum} & Bóng Dương ({len(dan_nums)} số)"
    elif agent_id == "bot_meta_adaptive":
        dan_nums = _fill_dan([de2_int] + bo_de_main + ranked_ints[:12], 12)
        dan_label = f"Dàn Đề Hội Đồng Tự Học ({len(dan_nums)} số · Meta-Bandit)"
    else:
        dan_nums = _fill_dan([de2_int] + bo_de_main + ranked_ints[:10], 10)
        dan_label = f"Dàn Đề 10 số mở rộng quanh bạch thủ {de2_int:02d}"

    # --- 2. Vé Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65) ---
    # Respect @SCHUYNHDUC1 cross-arrow rule: NEVER pair mirror AB-BA inside the same Xiên ticket!
    forbid_mirror_pair = agent_id in ("bot_yt_huynhduc", "bot_yt_hoangminhbac", "bot_yt_nhatquang")
    xien_tickets: list[dict[str, Any]] = []
    seen_t: set[str] = set()

    # Build up to 3 Xiên 2 tickets
    for i in range(len(lo_uniq)):
        for j in range(i + 1, len(lo_uniq)):
            a, b = lo_uniq[i], lo_uniq[j]
            if forbid_mirror_pair and int(b) == _mirror_num(int(a)):
                continue
            t_str = f"{min(a, b)}-{max(a, b)}"
            if t_str in seen_t:
                continue
            seen_t.add(t_str)
            r_x2 = (
                f"Xiên 2 mũi tên chéo ({a}-{b}, không ghép đảo cùng cặp)"
                if agent_id == "bot_yt_huynhduc"
                else f"Xiên 2 ghép từ mũi Lô chủ lực ({a} × {b})"
            )
            xien_tickets.append({"ticket": t_str, "kind": "xien2", "weight": 0.28, "reason": r_x2})
            if len(xien_tickets) >= 3:
                break
        if len(xien_tickets) >= 3:
            break

    # Fallback if mirror filter left < 2 Xiên 2 tickets
    if len(xien_tickets) < 2 and len(lo_uniq) >= 2:
        t_str = f"{min(lo_uniq[0], lo_uniq[1])}-{max(lo_uniq[0], lo_uniq[1])}"
        if t_str not in seen_t:
            seen_t.add(t_str)
            xien_tickets.append({"ticket": t_str, "kind": "xien2", "weight": 0.30, "reason": f"Xiên 2 cặp chủ lực ({t_str})"})

    # Build 1 Xiên 3 ticket (1 ăn 65)
    x3_pool: list[str] = []
    for n in lo_uniq:
        if forbid_mirror_pair and any(int(n) == _mirror_num(int(p)) for p in x3_pool):
            continue
        x3_pool.append(n)
        if len(x3_pool) >= 3:
            break
    if len(x3_pool) < 3:
        for n in lo_uniq:
            if n not in x3_pool:
                x3_pool.append(n)
            if len(x3_pool) >= 3:
                break
    if len(x3_pool) >= 3:
        t3 = "-".join(sorted(x3_pool[:3]))
        xien_tickets.append(
            {
                "ticket": t3,
                "kind": "xien3",
                "weight": 0.16,
                "reason": f"Xiên 3 mở rộng ({t3} · 1k ăn 65k)",
            }
        )

    return dan_nums, dan_label, xien_tickets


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


_META_TARGETS = ("lo2_nhay", "de2", "de3", "de_dan", "xien")
_META_TARGET_DECAY = {
    "lo2_nhay": 0.94,
    "de_dan": 0.96,
    "xien": 0.97,
    "de2": 0.985,
    "de3": 0.992,
}
_META_TARGET_PRIOR = {
    "lo2_nhay": EXACT_LOTO27_PRIOR,
    "de_dan": 0.125,
    "xien": 0.085,
    "de2": 0.01,
    "de3": 0.001,
}
_META_TARGET_SHRINK_K = {
    "lo2_nhay": 8.0,
    "de_dan": 10.0,
    "xien": 12.0,
    "de2": 18.0,
    "de3": 24.0,
}
_META_TARGET_LABELS_VI = {
    "lo2_nhay": "Lô 2 số",
    "de2": "Đề 2 số",
    "de3": "3 càng",
    "de_dan": "Dàn Đề",
    "xien": "Xiên 2/3",
}


def _default_meta_memory() -> dict[str, Any]:
    """Original v1 memory strictly for Bot #19 (`bot_meta_adaptive`)."""
    return {
        "peer_ewma": {},
        "regime_ewma": {},
        "recent_lessons": [],
        "days_observed": 0,
    }


def _default_v2all_memory() -> dict[str, Any]:
    """Independent v2All 5-target high-profit & win-event memory strictly for Bot #20 (`bot_meta_v2all`)."""
    return {
        "target_peer_ewma": {tk: {} for tk in _META_TARGETS},
        "target_regime_ewma": {tk: {} for tk in _META_TARGETS},
        "high_profit_playbooks": {tk: [] for tk in _META_TARGETS},
        "recent_lessons": [],
        "days_observed": 0,
    }


def _ensure_v2all_memory_schema(v2_mem: dict[str, Any]) -> dict[str, Any]:
    t_peer = v2_mem.setdefault("target_peer_ewma", {})
    t_reg = v2_mem.setdefault("target_regime_ewma", {})
    t_pb = v2_mem.setdefault("high_profit_playbooks", {})
    for tk in _META_TARGETS:
        t_peer.setdefault(tk, {})
        t_reg.setdefault(tk, {})
        t_pb.setdefault(tk, [])
    v2_mem.setdefault("recent_lessons", [])
    v2_mem.setdefault("days_observed", 0)
    return v2_mem


def _is_big_win_day(target_kind: str, net_pnl_cb: float, stake_cb: float, hit_any: bool) -> bool:
    if net_pnl_cb <= 0.0 or not hit_any:
        return False
    roi_pct = (net_pnl_cb / max(stake_cb, 1.0)) * 100.0
    if target_kind in ("de2", "de3"):
        return True
    if target_kind == "xien":
        return roi_pct >= 180.0 or net_pnl_cb >= 400_000.0
    if target_kind == "de_dan":
        return roi_pct >= 150.0 or net_pnl_cb >= 500_000.0
    return roi_pct >= 90.0 or net_pnl_cb >= 600_000.0


def _update_meta_memory_step(
    meta_mem: dict[str, Any],
    draw_date: str,
    y_loto_any_day: np.ndarray,
    peer_picks_by_agent: dict[str, list[str]],
    active_event_codes: list[str],
    decay: float = 0.94,
) -> dict[str, Any]:
    """
    Original Bot #19 (`bot_meta_adaptive`) causal memory update (unchanged):
    Updates exponentially decayed Lô 2 số hit/trial counts per peer bot (overall + per active event code).
    """
    peer_ewma: dict[str, dict[str, float]] = meta_mem.setdefault("peer_ewma", {})
    regime_ewma: dict[str, dict[str, dict[str, float]]] = meta_mem.setdefault("regime_ewma", {})
    day_scores: list[tuple[float, str, int, int]] = []

    for pid, st in peer_ewma.items():
        st["hits"] = float(st.get("hits", 0.0)) * decay
        st["trials"] = float(st.get("trials", 0.0)) * decay

    for pid, num_list in peer_picks_by_agent.items():
        if pid in ("bot_meta_adaptive", "bot_meta_v2all") or not num_list:
            continue
        hits = sum(1 for ns in num_list if y_loto_any_day[int(ns)] > 0.5)
        trials = len(num_list)
        st = peer_ewma.setdefault(pid, {"hits": 0.0, "trials": 0.0})
        st["hits"] += float(hits)
        st["trials"] += float(trials)
        day_scores.append((hits / max(1, trials), pid, hits, trials))

        for ev_code in active_event_codes[:5]:
            ev_bucket = regime_ewma.setdefault(ev_code, {})
            ev_st = ev_bucket.setdefault(pid, {"hits": 0.0, "trials": 0.0})
            ev_st["hits"] = float(ev_st.get("hits", 0.0)) * 0.95 + float(hits)
            ev_st["trials"] = float(ev_st.get("trials", 0.0)) * 0.95 + float(trials)

    meta_mem["days_observed"] = int(meta_mem.get("days_observed", 0)) + 1
    if day_scores:
        day_scores.sort(key=lambda x: (x[0], x[2]), reverse=True)
        name_map = {a.agent_id: a.display_name for a in AGENT_CATALOG}
        best = [f"{name_map.get(pid, pid)} ({h}/{tr})" for _, pid, h, tr in day_scores[:2] if h > 0]
        worst = [f"{name_map.get(pid, pid)} ({h}/{tr})" for _, pid, h, tr in day_scores[-2:] if h == 0]
        ev_str = ", ".join(active_event_codes[:2]) if active_event_codes else "ngày thường"
        lesson_txt = (
            f"Kỳ {draw_date} ({ev_str}): tăng điểm nhóm trúng cao [{', '.join(best) if best else 'không có'}]; "
            f"hạ nhịp nhóm trượt [{', '.join(worst) if worst else 'ổn định'}]."
        )
        lessons: list[dict[str, Any]] = meta_mem.setdefault("recent_lessons", [])
        lessons.insert(0, {"draw_date": draw_date, "events": list(active_event_codes[:3]), "lesson": lesson_txt})
        del lessons[10:]
    return meta_mem


def _update_v2all_memory_step(
    v2_mem: dict[str, Any],
    draw_date: str,
    active_event_codes: list[str],
    peer_target_outcomes: dict[str, dict[str, dict[str, Any]]] | None,
) -> dict[str, Any]:
    """
    Strictly causal v2All self-learning update for Bot #20 (`bot_meta_v2all`) AFTER observing day t outcome.
    Learns independently across ALL 5 targets (lo2_nhay, de2, de3, de_dan, xien) from the 19 other bots:
      - High-profit winning days (`profit_score`, `wins`, `big_wins`, `total_win_pnl_cb`)
      - Event-conditioned winning regimes (`target_regime_ewma[tk][evt_code][peer_id]`)
      - Structured `high_profit_playbooks[tk]` recording WHAT won, WHY the peer bot bet that way, and WHICH EVT_* triggered.
    """
    _ensure_v2all_memory_schema(v2_mem)
    target_peer_ewma: dict[str, dict[str, dict[str, float]]] = v2_mem["target_peer_ewma"]
    target_regime_ewma: dict[str, dict[str, dict[str, dict[str, float]]]] = v2_mem["target_regime_ewma"]
    playbooks: dict[str, list[dict[str, Any]]] = v2_mem["high_profit_playbooks"]
    name_map = {a.agent_id: a.display_name for a in AGENT_CATALOG}

    big_win_notes: list[str] = []
    if peer_target_outcomes:
        for tk in _META_TARGETS:
            tk_decay = _META_TARGET_DECAY[tk]
            tk_peers = target_peer_ewma[tk]
            tk_reg = target_regime_ewma[tk]
            for pid, pst in tk_peers.items():
                pst["wins"] = float(pst.get("wins", 0.0)) * tk_decay
                pst["days"] = float(pst.get("days", 0.0)) * tk_decay
                pst["profit_score"] = float(pst.get("profit_score", 0.0)) * tk_decay

            outcomes_tk = peer_target_outcomes.get(tk) or {}
            best_tk_win: tuple[float, str, dict[str, Any]] | None = None
            for pid, oc in outcomes_tk.items():
                if pid == "bot_meta_v2all":
                    continue
                stake = max(float(oc.get("stake_cb", 1_000.0)), 1_000.0)
                pnl = float(oc.get("pnl_cb", 0.0))
                won = bool(oc.get("won", pnl > 0.0))
                roi_ratio = float(np.clip(pnl / stake, -1.0, 12.0))
                prof_signal = roi_ratio * (1.25 if (won and pnl > 0.0) else 0.5)

                pst = tk_peers.setdefault(
                    pid,
                    {"wins": 0.0, "days": 0.0, "profit_score": 0.0, "big_wins": 0.0, "total_win_pnl_cb": 0.0},
                )
                pst["wins"] = float(pst.get("wins", 0.0)) + (1.0 if won else 0.0)
                pst["days"] = float(pst.get("days", 0.0)) + 1.0
                pst["profit_score"] = float(pst.get("profit_score", 0.0)) + prof_signal
                is_bw = _is_big_win_day(tk, pnl, stake, won)
                if won and pnl > 0.0:
                    pst["total_win_pnl_cb"] = float(pst.get("total_win_pnl_cb", 0.0)) + pnl
                if is_bw:
                    pst["big_wins"] = float(pst.get("big_wins", 0.0)) + 1.0
                    if best_tk_win is None or pnl > best_tk_win[0]:
                        best_tk_win = (pnl, pid, oc)

                for ev_code in active_event_codes[:5]:
                    eb = tk_reg.setdefault(ev_code, {})
                    est = eb.setdefault(pid, {"wins": 0.0, "days": 0.0, "profit_score": 0.0})
                    est["wins"] = float(est.get("wins", 0.0)) * max(0.95, tk_decay) + (1.0 if won else 0.0)
                    est["days"] = float(est.get("days", 0.0)) * max(0.95, tk_decay) + 1.0
                    est["profit_score"] = float(est.get("profit_score", 0.0)) * max(0.95, tk_decay) + prof_signal

            if best_tk_win is not None:
                bw_pnl, bw_pid, bw_oc = best_tk_win
                pb_list = playbooks[tk]
                pb_entry = {
                    "draw_date": draw_date,
                    "agent_id": bw_pid,
                    "display_name": name_map.get(bw_pid, bw_pid),
                    "pnl_cb": round(bw_pnl, 0),
                    "roi_day_pct": round(float(bw_oc.get("roi_pct", 0.0)), 1),
                    "winning_picks": list(bw_oc.get("winning_picks") or [])[:6],
                    "events": list(active_event_codes[:4]),
                    "method_note": str(bw_oc.get("reasoning") or "")[:160],
                }
                pb_list.insert(0, pb_entry)
                del pb_list[10:]
                big_win_notes.append(
                    f"{_META_TARGET_LABELS_VI[tk]}: {name_map.get(bw_pid, bw_pid)} (+{bw_pnl:,.0f} cb · trúng {', '.join(pb_entry['winning_picks'][:3])})"
                )

    v2_mem["days_observed"] = int(v2_mem.get("days_observed", 0)) + 1
    ev_str = ", ".join(active_event_codes[:3]) if active_event_codes else "ngày thường"
    if big_win_notes:
        lesson_txt = f"Kỳ {draw_date} ({ev_str}): Ghi nhận ngày thắng lãi lớn [{'; '.join(big_win_notes[:3])}] → tăng trọng số nhóm bot & phương pháp tương ứng khi gặp sự kiện này."
    else:
        lesson_txt = f"Kỳ {draw_date} ({ev_str}): Không có ngày nổ lãi đột biến ở 5 ví → duy trì phân bổ shrinkage an toàn theo 19 Bot."
    lessons: list[dict[str, Any]] = v2_mem.setdefault("recent_lessons", [])
    lessons.insert(0, {"draw_date": draw_date, "events": list(active_event_codes[:3]), "lesson": lesson_txt})
    del lessons[12:]
    return v2_mem


def advance_runtime_state_on_settle(
    db_states: dict[str, dict[str, Any]],
    draw_date: str,
    y_loto_any_day: np.ndarray,
    peer_picks_by_agent: dict[str, list[str]],
    active_event_codes: list[str],
    martingale_pnl_cb: float | None = None,
    peer_target_outcomes: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Pure state-transition helper used by live `settle_draw()` so multi-day YouTube frames,
    Martingale streak, Bot #19 (v1), and Bot #20 (v2All 5-target profit/event learner)
    advance faithfully in SQLite without ever guessing from recent draws.
    """
    updated: dict[str, dict[str, Any]] = {k: dict(v) for k, v in db_states.items()}

    # 1. Advance / reset multi-day YouTube Lô frames based on REAL draw outcome
    for aid, ch_key in _YT_FRAME_AGENT_TO_KEY.items():
        st = dict(updated.get(aid) or {})
        frame = st.get("frame")
        if isinstance(frame, dict) and "num" in frame:
            f_num = int(frame["num"])
            f_day = int(frame.get("day", 1))
            max_d = int(frame.get("max_days", 3))
            hit = bool(y_loto_any_day[f_num] > 0.5)
            history = list(st.get("frame_history") or [])
            if hit or f_day >= max_d:
                history.insert(
                    0,
                    {
                        "num": f"{f_num:02d}",
                        "closed_date": draw_date,
                        "days_held": f_day,
                        "result": "HIT" if hit else "EXPIRED",
                    },
                )
                st["frame"] = None
                st["frame_history"] = history[:8]
            else:
                frame = dict(frame)
                frame["day"] = f_day + 1
                st["frame"] = frame
            st["channel_key"] = ch_key
            updated[aid] = st

    # 2. Update Martingale streak
    m_st = dict(updated.get("bot_martingale") or {"martingale_streak": 0})
    cur_ms = int(m_st.get("martingale_streak", 0))
    if martingale_pnl_cb is not None:
        if martingale_pnl_cb < 0.0:
            cur_ms = min(cur_ms + 1, 12)
        elif martingale_pnl_cb > 0.0:
            cur_ms = 0
    m_st["martingale_streak"] = cur_ms
    updated["bot_martingale"] = m_st

    # 3. Update Bot #19 (`bot_meta_adaptive` v1 — original behavior preserved)
    meta_st = dict(updated.get("bot_meta_adaptive") or _default_meta_memory())
    _update_meta_memory_step(meta_st, draw_date, y_loto_any_day, peer_picks_by_agent, active_event_codes)
    updated["bot_meta_adaptive"] = meta_st

    # 4. Update Bot #20 (`bot_meta_v2all` — 5-target high-profit & win-event learner)
    v2_st = _ensure_v2all_memory_schema(dict(updated.get("bot_meta_v2all") or _default_v2all_memory()))
    _update_v2all_memory_step(v2_st, draw_date, active_event_codes, peer_target_outcomes)
    updated["bot_meta_v2all"] = v2_st
    return updated


class ArenaBotCouncil:
    """Manages state and daily decision-making for all 19 Arena Bots (strictly causal <= t-1)."""

    def __init__(
        self,
        initial_cb: float = 10_000_000.0,
        payout_spec_lo2: PayoutSpec | None = None,
        root: Path | None = None,
    ) -> None:
        self.initial_cb = float(initial_cb)
        self.root = root
        self.payout_spec_lo2 = payout_spec_lo2 or PayoutSpec("lo2_nhay", 27.0, 99.0, "count", "near_fair:lo2_nhay")
        self.e4_trans = E4TransitionExpert(target="loto27", prior_strength=600.0, half_life_days=730.0)
        self.e8_count = E8CountWORExpert(target="lo2_nhay", half_life_days=730.0)
        self.e9_de3 = E9ThreeDigitBayesExpert(target="de3", half_life_days=1095.0)
        self.martingale_streak: int = 0
        # Stateful multi-day Lô frames (strictly causal: updated ONLY in update_after_draw / settle_draw)
        self.yt_frames: dict[str, dict[str, Any]] = {}
        self.yt_frame_history: dict[str, list[dict[str, Any]]] = {}
        self.meta_memory: dict[str, Any] = _default_meta_memory()
        self.meta_v2all_memory: dict[str, Any] = _default_v2all_memory()
        self._runtime_loaded_from_db: bool = False

    def export_runtime_state(self) -> dict[str, dict[str, Any]]:
        """Serialize persistent runtime state for SQLite `bot_runtime_state` table."""
        _ensure_v2all_memory_schema(self.meta_v2all_memory)
        out: dict[str, dict[str, Any]] = {
            "bot_martingale": {"martingale_streak": int(self.martingale_streak)},
            "bot_meta_adaptive": {
                "peer_ewma": self.meta_memory.get("peer_ewma", {}),
                "regime_ewma": self.meta_memory.get("regime_ewma", {}),
                "recent_lessons": self.meta_memory.get("recent_lessons", [])[:10],
                "days_observed": int(self.meta_memory.get("days_observed", 0)),
            },
            "bot_meta_v2all": {
                "target_peer_ewma": self.meta_v2all_memory.get("target_peer_ewma", {}),
                "target_regime_ewma": self.meta_v2all_memory.get("target_regime_ewma", {}),
                "high_profit_playbooks": {
                    tk: list((self.meta_v2all_memory.get("high_profit_playbooks") or {}).get(tk, []))[:10]
                    for tk in _META_TARGETS
                },
                "recent_lessons": self.meta_v2all_memory.get("recent_lessons", [])[:12],
                "days_observed": int(self.meta_v2all_memory.get("days_observed", 0)),
            },
        }
        for aid, ch_key in _YT_FRAME_AGENT_TO_KEY.items():
            f = self.yt_frames.get(ch_key)
            out[aid] = {
                "channel_key": ch_key,
                "frame": dict(f) if isinstance(f, dict) else None,
                "frame_history": list(self.yt_frame_history.get(ch_key, []))[:8],
            }
        return out

    def load_runtime_state(self, db_states: dict[str, dict[str, Any]]) -> None:
        """Restore exact multi-day YouTube frames, Martingale streak, Bot #19 (v1), and Bot #20 (v2All) memory from SQLite."""
        if not db_states:
            return
        self._runtime_loaded_from_db = True
        self.yt_frames = {}
        self.yt_frame_history = {}
        for aid, ch_key in _YT_FRAME_AGENT_TO_KEY.items():
            st = db_states.get(aid) or {}
            fr = st.get("frame")
            if isinstance(fr, dict) and "num" in fr:
                self.yt_frames[ch_key] = {
                    "num": int(fr["num"]),
                    "day": int(fr.get("day", 1)),
                    "max_days": int(fr.get("max_days", 3)),
                    "started_date": str(fr.get("started_date", "")),
                }
            if isinstance(st.get("frame_history"), list):
                self.yt_frame_history[ch_key] = list(st["frame_history"])[:8]
        m_st = db_states.get("bot_martingale") or {}
        if "martingale_streak" in m_st:
            self.martingale_streak = int(m_st["martingale_streak"])
        meta_st = db_states.get("bot_meta_adaptive")
        if isinstance(meta_st, dict) and "peer_ewma" in meta_st:
            self.meta_memory = {
                "peer_ewma": dict(meta_st.get("peer_ewma") or {}),
                "regime_ewma": dict(meta_st.get("regime_ewma") or {}),
                "recent_lessons": list(meta_st.get("recent_lessons") or [])[:10],
                "days_observed": int(meta_st.get("days_observed", 0)),
            }
        v2_st = db_states.get("bot_meta_v2all")
        if isinstance(v2_st, dict) and "target_peer_ewma" in v2_st:
            self.meta_v2all_memory = _ensure_v2all_memory_schema(
                {
                    "target_peer_ewma": dict(v2_st.get("target_peer_ewma") or {}),
                    "target_regime_ewma": dict(v2_st.get("target_regime_ewma") or {}),
                    "high_profit_playbooks": dict(v2_st.get("high_profit_playbooks") or {}),
                    "recent_lessons": list(v2_st.get("recent_lessons") or [])[:12],
                    "days_observed": int(v2_st.get("days_observed", 0)),
                }
            )

    def _get_or_init_frame(self, ch_key: str, candidate_num: int, max_days: int, draw_date: str = "") -> tuple[int, int]:
        """Return (frame_number, frame_day in 1..max_days) without mutating past outcomes."""
        st = self.yt_frames.get(ch_key)
        if st is None or int(st.get("day", 0)) <= 0 or int(st.get("day", 0)) > max_days:
            self.yt_frames[ch_key] = {
                "num": int(candidate_num),
                "day": 1,
                "max_days": int(max_days),
                "started_date": draw_date,
            }
            return int(candidate_num), 1
        return int(st["num"]), int(st["day"])

    def warmup(
        self,
        X: np.ndarray,
        y_loto_any: np.ndarray,
        y_lo2_count: np.ndarray,
        y_de3: np.ndarray,
        meta: pd.DataFrame,
        end_idx: int,
    ) -> None:
        self.e4_trans.warmup(X, y_loto_any, meta, end_idx)
        self.e8_count.warmup(X, y_lo2_count, meta, end_idx)
        self.e9_de3.warmup(X, y_de3, meta, end_idx)
        if not self._runtime_loaded_from_db:
            self.martingale_streak = 0
            self.yt_frames = {}
            self.yt_frame_history = {}
            self.meta_memory = _default_meta_memory()
            self.meta_v2all_memory = _default_v2all_memory()
            self.meta_v2all_memory = _default_v2all_memory()

    def update_after_draw(
        self,
        y_loto_any_day: np.ndarray,
        y_lo2_count_day: np.ndarray,
        y_de3_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        martingale_pnl_cb: float | None = None,
        decisions_day: dict[str, dict[str, Any]] | None = None,
        active_event_codes: list[str] | None = None,
        peer_target_outcomes: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        draw_date = str(meta_row.get("draw_date", ""))
        self.e4_trans.update_day(y_loto_any_day, meta_row, day_idx)
        self.e8_count.update_day(y_lo2_count_day, meta_row, day_idx)
        self.e9_de3.update_day(y_de3_day, meta_row, day_idx)
        if martingale_pnl_cb is not None:
            if martingale_pnl_cb < 0.0:
                self.martingale_streak = min(self.martingale_streak + 1, 12)
            elif martingale_pnl_cb > 0.0:
                self.martingale_streak = 0

        # Advance or reset stateful YouTube Lô frames AFTER observing day t outcome
        for ch_key in list(self.yt_frames.keys()):
            st = self.yt_frames[ch_key]
            f_num = int(st["num"])
            f_day = int(st["day"])
            max_d = int(st["max_days"])
            hit = bool(y_loto_any_day[f_num] > 0.5)
            if hit or f_day >= max_d:
                hist = self.yt_frame_history.setdefault(ch_key, [])
                hist.insert(
                    0,
                    {
                        "num": f"{f_num:02d}",
                        "closed_date": draw_date,
                        "days_held": f_day,
                        "result": "HIT" if hit else "EXPIRED",
                    },
                )
                del hist[8:]
                del self.yt_frames[ch_key]
            else:
                st["day"] = f_day + 1

        # Update Bot #19 (Meta-Adaptive v1 — unchanged) & Bot #20 (v2All — 5-target profit & win-event memory)
        if decisions_day:
            peer_picks = {
                aid: [str(al["number_str"]).zfill(2)[-2:] for al in dec.get("allocations", [])]
                for aid, dec in decisions_day.items()
                if aid not in ("bot_meta_adaptive", "bot_meta_v2all")
            }
            _update_meta_memory_step(
                self.meta_memory,
                draw_date=draw_date,
                y_loto_any_day=y_loto_any_day,
                peer_picks_by_agent=peer_picks,
                active_event_codes=list(active_event_codes or []),
            )
        if peer_target_outcomes:
            _update_v2all_memory_step(
                self.meta_v2all_memory,
                draw_date=draw_date,
                active_event_codes=list(active_event_codes or []),
                peer_target_outcomes=peer_target_outcomes,
            )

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

        # ===================================================================
        # 7 YOUTUBE CHANNEL HYBRID AI BOTS (Layer 1: 365d Causal Channel Rules
        # + Layer 2: Live Gemini Few-Shot RAG reading data/youtube_personas/)
        # ===================================================================
        f30 = X_day[:, feat_idx["freq_loto_30"]]
        is_prev_hit = X_day[:, feat_idx["is_prev_day_hit"]]
        prev_g7 = X_day[:, feat_idx["is_prev_g7_hit"]]
        wd_val = int(meta_row.get("weekday", 0))
        wd_vi = WEEKDAY_VI.get(wd_val, f"Thứ {wd_val + 2}")
        is_weekend = wd_val >= 5  # Thứ 7 / Chủ Nhật
        try:
            dom = datetime.strptime(draw_date, "%Y-%m-%d").day
        except Exception:
            dom = 15
        is_month_boundary = dom <= 3 or dom >= 28

        prev_gdb_arr = np.where(prev_gdb > 0.5)[0]
        prev_gdb_num = int(prev_gdb_arr[0]) if len(prev_gdb_arr) > 0 else int(top5[0])
        prev_g1_arr = np.where(prev_g1 > 0.5)[0]
        prev_g1_num = int(prev_g1_arr[0]) if len(prev_g1_arr) > 0 else _mirror_num(prev_gdb_num)
        bo_de_prev = _expand_bo_de_ints(prev_gdb_num)

        # Shared strictly causal summary dict passed to Gemini Few-Shot RAG only on live commit
        shared_causal_ctx: dict[str, Any] = {}
        active_ev_codes: list[str] = [e.event_code for e in events]
        if is_weekend and "EVT_WEEKEND_REGIME" not in active_ev_codes:
            active_ev_codes.append("EVT_WEEKEND_REGIME")
        if is_month_boundary and "EVT_MONTH_BOUNDARY" not in active_ev_codes:
            active_ev_codes.append("EVT_MONTH_BOUNDARY")
        if include_live_llm_bot:
            muted_h_list = [int(d) for d in range(10) if h_mute[d * 10] >= 2.0]
            muted_t_list = [int(d) for d in range(10) if t_mute[d] >= 2.0]
            multi_list = [f"{int(k):02d}({int(round(prev_cnt[k]))}nh)" for k in np.where(prev_cnt >= 2.0)[0][:6]]
            mir_pairs = sorted(
                {
                    f"{min(k, _mirror_num(k)):02d}-{max(k, _mirror_num(k)):02d}"
                    for k in np.where((is_prev_hit > 0.5) & (mir_prev > 0.5))[0]
                    if k != _mirror_num(k)
                }
            )[:5]
            falling_top = [f"{int(k):02d}" for k in np.argsort(prev_cnt + 0.5 * f7)[::-1][:6]]
            freq30_top = [f"{int(k):02d}({f30[k]*100:.0f}%)" for k in np.argsort(f30)[::-1][:6]]
            shared_causal_ctx = {
                "prev_gdb_last2": f"{prev_gdb_num:02d}",
                "prev_g1_last2": f"{prev_g1_num:02d}",
                "bo_de_bong_duong_prev_gdb": [f"{x:02d}" for x in bo_de_prev],
                "muted_heads": muted_h_list,
                "muted_tails": muted_t_list,
                "multi_hit_yesterday": multi_list,
                "mirror_pairs_yesterday": mir_pairs,
                "falling_candidates": falling_top,
                "top_freq_30d": freq30_top,
                "bridge_streaks": [f"{bn}->{num}({sl}d)" for bn, num, sl in bridge_streaks[:4]],
                "is_weekend": is_weekend,
                "is_month_boundary": is_month_boundary,
                "active_events": active_ev_codes,
            }

        staged_yt_jobs: list[dict[str, Any]] = []

        def _finalize_yt_bot(
            agent_id: str,
            channel_key: str,
            base_scores: np.ndarray,
            layer1_picks: list[dict[str, Any]],
            layer1_de2: str,
            layer1_de3: str,
            base_pct: float,
            is_surge: bool,
            event_tag: str,
            extra_ctx: dict[str, Any] | None = None,
            pace_idx: int = 0,
        ) -> dict[str, Any]:
            p_vec = _scores_to_probs(base_scores, strength=0.048)
            budget_yt, rec_yt, st_yt, suf_yt = _sizing_context(agent_id, base_pct, min_picks=len(layer1_picks))
            if include_live_llm_bot and active_router.is_configured():
                ctx_ch = dict(shared_causal_ctx)
                if extra_ctx:
                    ctx_ch.update(extra_ctx)
                ctx_ch["layer1_rule_candidates"] = [
                    {"number": p["number"], "weight": round(float(p["weight"]), 3), "reason": p["reason"]}
                    for p in layer1_picks
                ]
                staged_yt_jobs.append(
                    {
                        "agent_id": agent_id,
                        "channel_key": channel_key,
                        "p_vec": p_vec,
                        "budget_yt": budget_yt,
                        "rec_yt": rec_yt,
                        "st_yt": st_yt,
                        "suf_yt": suf_yt,
                        "is_surge": is_surge,
                        "event_tag": event_tag,
                        "layer1_picks": layer1_picks,
                        "layer1_de2": layer1_de2,
                        "layer1_de3": layer1_de3,
                        "ctx_ch": ctx_ch,
                        "pace_idx": pace_idx,
                    }
                )
            idxs_yt = np.array([int(p["number"]) for p in layer1_picks], dtype=np.int32)
            wts_yt = np.array([float(p["weight"]) for p in layer1_picks], dtype=np.float64)
            reasons_yt = {int(p["number"]): f"{p['reason']}{suf_yt}" for p in layer1_picks}
            allocs_yt = _make_allocations(idxs_yt, wts_yt, budget_yt, p_vec, reasons_yt, is_surge, event_tag)
            return {
                "probs_loto27": p_vec,
                "allocations": allocs_yt,
                "is_event_surge": is_surge,
                "event_tags": event_tag,
                "de2_pick": layer1_de2,
                "de3_pick": layer1_de3,
                "recovery_mult": rec_yt,
                "loss_streak": st_yt,
            }

        # 12. bot_yt_hoangminhbac (@HoangMinhBackenhmoi: Ma trận Chạm-Tổng + Bộ bóng dương ±5 + Song thủ nghiêng kết + Khung 3N 1:3:6)
        s_hmb = (
            1.2 * (h_mute >= 2.0)
            + 0.45 * h_mute
            + 0.75 * is_prev_hit * (0.5 + 0.5 * mir_prev)
            + 0.85 * f_bd
            + 0.55 * f_tch
            + 0.45 * lag7
            + 0.35 * st30
            + 0.20 * gap_z
        )
        # Choose 2 Song thủ pairs (AB-BA tilted 60/40) + 1 stateful Lô khung 3N (1:3:6 weight!)
        hmb_order = [int(k) for k in np.argsort(s_hmb)[::-1]]
        hmb_frame_cand = next((k for k in hmb_order if k % 11 != 0), hmb_order[0])
        hmb_f_num, hmb_f_day = self._get_or_init_frame("hoang_minh_bac", hmb_frame_cand, max_days=3, draw_date=draw_date)
        hmb_frame_ratio = {1: 1.0, 2: 3.0, 3: 6.0}.get(hmb_f_day, 1.0)
        hmb_picks: list[dict[str, Any]] = [
            {
                "number": f"{hmb_f_num:02d}",
                "weight": 0.16 * hmb_frame_ratio,
                "reason": f"Lô khung 3N ngày {hmb_f_day}/3 tỷ lệ 1:3:6 (hệ số ×{int(hmb_frame_ratio)}).",
            }
        ]
        used_hmb = {hmb_f_num}
        pair_count = 0
        for cand in hmb_order:
            if pair_count >= 2:
                break
            mir = _mirror_num(cand)
            if cand in used_hmb or mir in used_hmb or cand == mir:
                continue
            used_hmb.update((cand, mir))
            ket, lot = (cand, mir) if s_hmb[cand] >= s_hmb[mir] else (mir, cand)
            hmb_picks.append(
                {
                    "number": f"{ket:02d}",
                    "weight": 0.30,
                    "reason": f"Song thủ {ket:02d}-{lot:02d} (nghiêng con kết {ket:02d} tỷ lệ 60/40 · ma trận {wd_vi}).",
                }
            )
            hmb_picks.append(
                {
                    "number": f"{lot:02d}",
                    "weight": 0.20,
                    "reason": f"Song thủ {ket:02d}-{lot:02d} (con lót 40% chống lộn theo Hoàng Minh Bắc).",
                }
            )
            pair_count += 1
        hmb_de2_i = max(bo_de_prev, key=lambda x: float(s_hmb[x]))
        hmb_de2 = f"{hmb_de2_i:02d}"
        hmb_de3 = f"{((prev_gdb_num // 10 + prev_gdb_num % 10) % 10)}{hmb_de2}"
        hmb_surge = ("EVT_HEAD_TAIL_MUTE" in ev_map) or (hmb_f_day == 3)
        hmb_base_pct = (0.024 if is_weekend else 0.036) * (1.28 if hmb_f_day == 3 else (1.12 if hmb_f_day == 2 else 1.0))
        hmb_tag = f"HMB_KHUNG_N{hmb_f_day}" if hmb_f_day >= 2 else ("EVT_WEEKEND_REGIME" if is_weekend else ("EVT_HEAD_TAIL_MUTE" if "EVT_HEAD_TAIL_MUTE" in ev_map else "HMB_MA_TRAN"))
        out["bot_yt_hoangminhbac"] = _finalize_yt_bot(
            "bot_yt_hoangminhbac",
            "hoang_minh_bac",
            s_hmb,
            hmb_picks,
            hmb_de2,
            hmb_de3,
            hmb_base_pct,
            hmb_surge,
            hmb_tag,
            extra_ctx={"lo_khung_3n_state": f"Số {hmb_f_num:02d} đang ở ngày {hmb_f_day}/3 (tỷ lệ vốn 1:3:6)"},
            pace_idx=0,
        )

        # 13. bot_yt_nhatquang (@nhatquangxsmb6789: 4 hạng mục lê đôi / lê đơn / lê kết / quả đào · chia đều vốn)
        s_nq = (
            1.35 * (prev_cnt >= 2.0)
            + 0.75 * mir_prev
            + 0.65 * f_bd
            + 0.55 * is_dbl
            + 0.50 * f14
            + 0.35 * gap_z
            + 0.30 * st100
        )
        nq_order = [int(k) for k in np.argsort(s_nq)[::-1]]
        nq_doi_a = next((k for k in nq_order if k != _mirror_num(k)), nq_order[0])
        nq_doi_b = _mirror_num(nq_doi_a)
        used_nq = {nq_doi_a, nq_doi_b}
        nq_don = next(k for k in nq_order if k not in used_nq)
        used_nq.add(nq_don)
        nq_ket = next(k for k in nq_order if k not in used_nq)
        used_nq.add(nq_ket)
        nq_dao_cands = [x for x in bo_de_prev if x not in used_nq] or [k for k in nq_order if k not in used_nq]
        nq_dao_lo = max(nq_dao_cands, key=lambda x: float(s_nq[x]))
        nq_picks = [
            {"number": f"{nq_doi_a:02d}", "weight": 0.20, "reason": f"Lê đôi ({nq_doi_a:02d}-{nq_doi_b:02d}) · chia đều vốn không bỏ hết trứng vào 1 giỏ."},
            {"number": f"{nq_doi_b:02d}", "weight": 0.20, "reason": f"Lê đôi đảo ({nq_doi_a:02d}-{nq_doi_b:02d}) · cân bằng 2 chiều."},
            {"number": f"{nq_don:02d}", "weight": 0.20, "reason": f"Lê đơn (bạch thủ {nq_don:02d}) · lọc nhịp 14 ngày & 2 nháy."},
            {"number": f"{nq_ket:02d}", "weight": 0.20, "reason": f"Lê kết (chốt cuối {nq_ket:02d}) · đồng thuận cao nhất."},
            {"number": f"{nq_dao_lo:02d}", "weight": 0.20, "reason": f"Quả đào lót Lô (bộ bóng dương từ G.ĐB {prev_gdb_num:02d})."},
        ]
        nq_de2_i = max(bo_de_prev, key=lambda x: float(s_nq[x]) + (0.6 if x % 11 == 0 else 0.0))
        nq_de2 = f"{nq_de2_i:02d}"
        nq_de3 = f"{int(BONG_DUONG[nq_de2_i // 10])}{nq_de2}"
        nq_surge = ("EVT_MULTI_HIT_YESTERDAY" in ev_map) or is_month_boundary
        nq_tag = "EVT_MONTH_BOUNDARY" if is_month_boundary else ("EVT_MULTI_HIT_YESTERDAY" if "EVT_MULTI_HIT_YESTERDAY" in ev_map else "NQ_4_HANG_MUC")
        out["bot_yt_nhatquang"] = _finalize_yt_bot(
            "bot_yt_nhatquang",
            "nhat_quang",
            s_nq,
            nq_picks,
            nq_de2,
            nq_de3,
            0.032 if not is_month_boundary else 0.026,
            nq_surge,
            nq_tag,
            extra_ctx={"von_rule": "Chia đều 20% mỗi số (lê đôi, lê đơn, lê kết, đào)"},
            pace_idx=1,
        )

        # 14. bot_yt_huynhduc (@SCHUYNHDUC1: Cầu 3T phễu 4 tầng + Lô khung 3N bọc lót + né cụm số xấu 49-53/13-31/29-92)
        s_hd = (
            1.15 * f_bd
            + 0.70 * f_sum
            + 0.65 * f_tch
            + 0.75 * p_e4
            + 0.50 * (h_mute >= 2.0)
            + 0.35 * f30
        )
        for bname, num_s, sl in bridge_streaks[:4]:
            s_hd[int(num_s)] += 0.90 + 0.15 * sl
        # Penalize bad number cluster explicitly per @SCHUYNHDUC1 rule
        for bad_n in _BAD_CLUSTER_HUYNHDUC:
            s_hd[bad_n] -= 3.5
        hd_order = [int(k) for k in np.argsort(s_hd)[::-1] if int(k) not in _BAD_CLUSTER_HUYNHDUC]
        hd_f_num, hd_f_day = self._get_or_init_frame("sc_huynh_duc", hd_order[0], max_days=3, draw_date=draw_date)
        used_hd = {hd_f_num}
        hd_picks: list[dict[str, Any]] = [
            {
                "number": f"{hd_f_num:02d}",
                "weight": 0.24 * (1.0 + 0.25 * (hd_f_day - 1)),
                "reason": f"Lô khung 3N ngày {hd_f_day}/3 (bọc lót chống ngày cầu ảo theo SC Huỳnh Đức).",
            }
        ]
        # Add 4 more picks strictly avoiding mirrors inside the same Xiên cross-arrow group & bad cluster
        for cand in hd_order:
            if len(hd_picks) >= 5:
                break
            if cand in used_hd or _mirror_num(cand) in used_hd:
                continue
            used_hd.add(cand)
            role_txt = (
                "Quả lê duy nhất (phễu 3T tầng cuối · né cụm 49-53/13-31/29-92)."
                if len(hd_picks) == 1
                else "Cầu 3T ghép Xiên mũi tên chéo (không ghép đảo cùng cặp)."
            )
            hd_picks.append({"number": f"{cand:02d}", "weight": 0.22 if len(hd_picks) == 1 else 0.17, "reason": role_txt})
        hd_bo_safe = [x for x in bo_de_prev if x not in _BAD_CLUSTER_HUYNHDUC] or hd_order[:4]
        hd_de2_i = max(hd_bo_safe, key=lambda x: float(s_hd[x]))
        hd_de2 = f"{hd_de2_i:02d}"
        hd_de3 = f"{(hd_de2_i // 10 + hd_de2_i % 10) % 10}{hd_de2}"
        hd_surge = ("EVT_BRIDGE_STREAK_3D" in ev_map) or (hd_f_day == 3)
        hd_tag = "EVT_BRIDGE_3T" if "EVT_BRIDGE_STREAK_3D" in ev_map else f"HD_KHUNG_N{hd_f_day}"
        out["bot_yt_huynhduc"] = _finalize_yt_bot(
            "bot_yt_huynhduc",
            "sc_huynh_duc",
            s_hd,
            hd_picks,
            hd_de2,
            hd_de3,
            0.036 if hd_surge else 0.03,
            hd_surge,
            hd_tag,
            extra_ctx={
                "lo_khung_3n_state": f"Số {hd_f_num:02d} ngày {hd_f_day}/3",
                "avoid_bad_cluster": ["49", "53", "13", "31", "29", "92"],
            },
            pace_idx=2,
        )

        # 15. bot_yt_duybao (@DuyBao2905: Lô khung 3N + Lô kết tần suất 30 ngày đều + Đề bệt chạm đầu tuần & 2 cành)
        # Sweet-spot 30-day frequency curve centered near ~0.32 (active steady rhythm, not extreme drought)
        freq30_sweet = 1.0 - np.abs(f30 - 0.32) / 0.32
        s_db = (
            1.40 * np.clip(freq30_sweet, 0.0, 1.0)
            + 0.70 * f14
            + 0.55 * f_tch * (1.5 if wd_val <= 1 else 0.8)  # Bệt chạm đầu tuần Thứ 2 / Thứ 3
            + 0.50 * f_sum
            + 0.40 * st30
            + 0.25 * (gap_d <= 6.0)
        )
        db_order = [int(k) for k in np.argsort(s_db)[::-1]]
        db_f_num, db_f_day = self._get_or_init_frame("sc_duy_bao", db_order[0], max_days=3, draw_date=draw_date)
        used_db = {db_f_num}
        db_picks: list[dict[str, Any]] = [
            {
                "number": f"{db_f_num:02d}",
                "weight": 0.24 * (1.0 + 0.2 * (db_f_day - 1)),
                "reason": f"Lô khung 3N ngày {db_f_day}/3 (tần suất 30d={f30[db_f_num]*100:.0f}% · nhịp đều SC Duy Bảo).",
            }
        ]
        for cand in db_order:
            if len(db_picks) >= 5:
                break
            if cand in used_db:
                continue
            used_db.add(cand)
            lbl = "Lô kết chủ lực" if len(db_picks) <= 2 else "Ghép Xiên 2 tần suất 30d"
            db_picks.append(
                {
                    "number": f"{cand:02d}",
                    "weight": 0.22 if len(db_picks) <= 2 else 0.16,
                    "reason": f"{lbl} ({cand:02d} · TS 30 ngày {f30[cand]*100:.0f}%, 14d={f14[cand]*100:.0f}%).",
                }
            )
        # Cầu Đề 2 cành: ghép hàng trăm (G.ĐB 3 càng trước) × hàng đơn vị G.ĐB trước (hoặc bệt chạm đầu tuần)
        branch_h = int(top_de3_num[0])
        branch_t = prev_gdb_num % 10
        db_de2_cands = [branch_h * 10 + branch_t, branch_t * 10 + branch_h] + bo_de_prev[:4]
        db_de2_i = max(db_de2_cands, key=lambda x: float(s_db[x]) + (0.8 if (wd_val <= 1 and f_tch[x] > 0.5) else 0.0))
        db_de2 = f"{db_de2_i:02d}"
        db_de3 = f"{(prev_gdb_num // 10 + branch_t) % 10}{db_de2}"
        db_surge = ("EVT_HOT_STREAK" in ev_map) or (wd_val <= 1)
        db_tag = "DB_BET_CHAM_DAU_TUAN" if wd_val <= 1 else ("EVT_HOT_STREAK" if "EVT_HOT_STREAK" in ev_map else f"DB_KHUNG_N{db_f_day}")
        out["bot_yt_duybao"] = _finalize_yt_bot(
            "bot_yt_duybao",
            "sc_duy_bao",
            s_db,
            db_picks,
            db_de2,
            db_de3,
            0.034 if db_surge else 0.03,
            db_surge,
            db_tag,
            extra_ctx={"lo_khung_3n_state": f"Số {db_f_num:02d} ngày {db_f_day}/3", "cau_de_2_canh": f"{branch_h}x{branch_t}"},
            pace_idx=3,
        )

        # 16. bot_yt_manhquan (@SCMANHQUAN: 2 con lô chính + 2 con phụ lộn đảo + 1 con lô rơi + Đề tịnh tiến chạm bóng dương)
        s_mq = (
            1.15 * ewma
            + 0.85 * f_bd
            + 0.70 * f_tch
            + 0.65 * prev_cnt
            + 0.50 * mir_prev
            + 0.45 * is_dbl
            + 0.30 * gap_z
        )
        mq_order = [int(k) for k in np.argsort(s_mq)[::-1]]
        mq_picks: list[dict[str, Any]] = []
        used_mq: set[int] = set()
        # 2 chính + 2 lộn (4 numbers)
        for cand in mq_order:
            if len(mq_picks) >= 4:
                break
            mir = _mirror_num(cand)
            if cand in used_mq or mir in used_mq or cand == mir:
                continue
            used_mq.update((cand, mir))
            mq_picks.append(
                {
                    "number": f"{cand:02d}",
                    "weight": 0.26,
                    "reason": f"Lô chính chủ lực ({cand:02d} · lộn đảo {mir:02d} ghép xiên 3 theo SC Mạnh Quân).",
                }
            )
            mq_picks.append(
                {
                    "number": f"{mir:02d}",
                    "weight": 0.14,
                    "reason": f"Lô phụ lộn đảo chống lộn cầu của con chính {cand:02d}.",
                }
            )
        # + 1 con lô rơi chủ lực từ kỳ trước
        roi_order = [int(k) for k in np.argsort(prev_cnt + 0.8 * prev_gdb + 0.5 * prev_g1)[::-1]]
        mq_roi = next((k for k in roi_order if k not in used_mq), next(k for k in mq_order if k not in used_mq))
        mq_picks.append(
            {
                "number": f"{mq_roi:02d}",
                "weight": 0.20,
                "reason": f"Mũi lô rơi chủ lực (kỳ trước nổ {int(round(prev_cnt[mq_roi]))} nháy · SC Mạnh Quân).",
            }
        )
        # Đề tịnh tiến chạm bóng dương
        tinh_tien_a = (int(BONG_DUONG[prev_gdb_num // 10]) + 1) % 10
        tinh_tien_b = int(BONG_DUONG[prev_gdb_num % 10])
        mq_de2_i = tinh_tien_a * 10 + tinh_tien_b
        mq_de2 = f"{mq_de2_i:02d}"
        mq_de3 = f"{int(BONG_DUONG[mq_de2_i % 10])}{mq_de2}"
        mq_surge = ("EVT_GDB_DOUBLE" in ev_map) or bool(np.any(prev_cnt >= 2.0))
        mq_tag = "EVT_GDB_DOUBLE" if "EVT_GDB_DOUBLE" in ev_map else "MQ_2CHINH_2LON_ROI"
        out["bot_yt_manhquan"] = _finalize_yt_bot(
            "bot_yt_manhquan",
            "sc_manh_quan",
            s_mq,
            mq_picks,
            mq_de2,
            mq_de3,
            0.036 if mq_surge else 0.03,
            mq_surge,
            mq_tag,
            extra_ctx={"de_tinh_tien_bong_duong": mq_de2},
            pace_idx=4,
        )

        # 17. bot_yt_thuyentruong68 (@THUYENTRUONGSO686SC: Chuyên 3 mũi lô — Lô rơi 2-3 nháy · Lô Bạc Nhớ E4 chính/lót · Lô cặp bổ sung)
        s_tt = (
            2.20 * (prev_cnt >= 3.0)
            + 1.40 * (prev_cnt >= 2.0)
            + 0.90 * prev_gdb
            + 0.60 * prev_g1
            + 1.60 * (p_e4 - EXACT_LOTO27_PRIOR) * 10.0
            + 0.35 * f14
            + 0.25 * gap_z
        )
        used_tt: set[int] = set()
        tt_picks: list[dict[str, Any]] = []
        # Mũi 1: Lô rơi từ số nổ >=2-3 nháy (hoặc G.ĐB/G.1)
        roi_scores = 3.0 * prev_cnt + 1.5 * prev_gdb + 1.0 * prev_g1 + 0.1 * f7
        tt_roi = int(np.argmax(roi_scores))
        used_tt.add(tt_roi)
        tt_picks.append(
            {
                "number": f"{tt_roi:02d}",
                "weight": 0.25,
                "reason": f"Mũi 1 Lô rơi (hôm qua nổ {int(round(prev_cnt[tt_roi]))} nháy · Thuyền Trưởng 68).",
            }
        )
        # Mũi 2: Lô Bạc Nhớ (cặp chính/lót theo E4 transition)
        bn_order = [int(k) for k in np.argsort(p_e4)[::-1] if int(k) not in used_tt]
        bn_chinh = bn_order[0]
        bn_lot = _mirror_num(bn_chinh) if _mirror_num(bn_chinh) not in used_tt and _mirror_num(bn_chinh) != bn_chinh else bn_order[1]
        used_tt.update((bn_chinh, bn_lot))
        tt_picks.append(
            {
                "number": f"{bn_chinh:02d}",
                "weight": 0.24,
                "reason": f"Mũi 2 Bạc Nhớ chính (P chuyển tiếp E4={p_e4[bn_chinh]*100:.1f}%).",
            }
        )
        tt_picks.append(
            {
                "number": f"{bn_lot:02d}",
                "weight": 0.17,
                "reason": f"Mũi 2 Bạc Nhớ lót bảo vệ của {bn_chinh:02d}.",
            }
        )
        # Mũi 3: Lô cặp bổ sung
        cap_order = [int(k) for k in np.argsort(0.6 * f14 + 0.4 * gap_z)[::-1] if int(k) not in used_tt]
        cap_a = next((k for k in cap_order if _mirror_num(k) not in used_tt and k != _mirror_num(k)), cap_order[0])
        cap_b = _mirror_num(cap_a) if _mirror_num(cap_a) not in used_tt and _mirror_num(cap_a) != cap_a else next(k for k in cap_order if k != cap_a)
        used_tt.update((cap_a, cap_b))
        tt_picks.append({"number": f"{cap_a:02d}", "weight": 0.17, "reason": f"Mũi 3 Lô cặp bổ sung ({cap_a:02d}-{cap_b:02d})."})
        tt_picks.append({"number": f"{cap_b:02d}", "weight": 0.17, "reason": f"Mũi 3 Lô cặp bổ sung ({cap_a:02d}-{cap_b:02d})."})

        tt_de2 = f"{bn_chinh:02d}"
        max_prev_nh = int(round(float(np.max(prev_cnt))))
        tt_de3 = f"{(max_prev_nh + bn_chinh // 10) % 10}{tt_de2}"
        tt_surge = ("EVT_MULTI_HIT_YESTERDAY" in ev_map) or (max_prev_nh >= 3)
        tt_tag = "TT68_ROI_3NHAY" if max_prev_nh >= 3 else ("EVT_MULTI_HIT_YESTERDAY" if tt_surge else "TT68_3_MUI_LO")
        out["bot_yt_thuyentruong68"] = _finalize_yt_bot(
            "bot_yt_thuyentruong68",
            "thuyen_truong_68",
            s_tt,
            tt_picks,
            tt_de2,
            tt_de3,
            0.042 if max_prev_nh >= 3 else (0.035 if tt_surge else 0.03),
            tt_surge,
            tt_tag,
            extra_ctx={"mui_1_roi": f"{tt_roi:02d}", "mui_2_bac_nho": [f"{bn_chinh:02d}", f"{bn_lot:02d}"]},
            pace_idx=5,
        )

        # 18. bot_yt_kinhnghiem (@kinhnghiemsoicau-p7u: Cầu ghép vị trí ăn thông 3-4N + tần suất 30 ngày + Lô khung 2 ngày)
        s_kn = (
            1.10 * f30
            + 0.70 * prev_g1
            + 0.60 * prev_g7
            + 0.55 * p_e4
            + 0.35 * f14
            + 0.25 * lag7
        )
        kn_br_map: dict[int, str] = {}
        for bname, num_s, sl in bridge_streaks[:4]:
            ki = int(num_s)
            s_kn[ki] += 1.30 + 0.25 * sl
            kn_br_map[ki] = f"Cầu ghép vị trí {bname} ăn thông {sl} kỳ + TS 30d={f30[ki]*100:.0f}%."
        kn_order = [int(k) for k in np.argsort(s_kn)[::-1]]
        kn_f_num, kn_f_day = self._get_or_init_frame("kinh_nghiem_soi_cau", kn_order[0], max_days=2, draw_date=draw_date)
        kn_frame_w = 1.0 if kn_f_day == 1 else 2.5
        used_kn = {kn_f_num}
        kn_picks: list[dict[str, Any]] = [
            {
                "number": f"{kn_f_num:02d}",
                "weight": 0.20 * kn_frame_w,
                "reason": f"Lô khung 2N ngày {kn_f_day}/2 tỷ lệ 1:2.5 (TS 30 ngày={f30[kn_f_num]*100:.0f}% · Kinh Nghiệm Soi Cầu).",
            }
        ]
        for cand in kn_order:
            if len(kn_picks) >= 5:
                break
            if cand in used_kn:
                continue
            used_kn.add(cand)
            r_txt = kn_br_map.get(cand, f"Cầu vị trí G.1/G.7 đối chiếu tần suất 30 ngày ({f30[cand]*100:.0f}%).")
            kn_picks.append({"number": f"{cand:02d}", "weight": 0.22 if cand in kn_br_map else 0.18, "reason": r_txt})
        kn_de2 = f"{int(kn_order[0]):02d}"
        kn_de3 = f"{top_de3_num[0]}{kn_de2}"
        kn_surge = ("EVT_BRIDGE_STREAK_3D" in ev_map) or (kn_f_day == 2)
        kn_tag = "EVT_BRIDGE_STREAK_3D" if "EVT_BRIDGE_STREAK_3D" in ev_map else f"KN_KHUNG2N_D{kn_f_day}"
        out["bot_yt_kinhnghiem"] = _finalize_yt_bot(
            "bot_yt_kinhnghiem",
            "kinh_nghiem_soi_cau",
            s_kn,
            kn_picks,
            kn_de2,
            kn_de3,
            0.038 if kn_f_day == 2 else (0.035 if "EVT_BRIDGE_STREAK_3D" in ev_map else 0.03),
            kn_surge,
            kn_tag,
            extra_ctx={"lo_khung_2n_state": f"Số {kn_f_num:02d} đang ở ngày {kn_f_day}/2 (tỷ lệ 1:2.5)"},
            pace_idx=6,
        )

        # Execute all 7 YouTube live Gemini Few-Shot RAG calls concurrently (cuts live commit ~3.5x!)
        if staged_yt_jobs:
            def _run_one_rag(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                res = generate_youtube_bot_picks_rag(
                    router=active_router,
                    channel_key=job["channel_key"],
                    draw_date=draw_date,
                    station=st_name,
                    weekday_vi=wd_vi,
                    active_event_codes=active_ev_codes,
                    causal_context=job["ctx_ch"],
                    fallback_picks=job["layer1_picks"],
                    fallback_de2=job["layer1_de2"],
                    fallback_de3=job["layer1_de3"],
                    root=self.root,
                    k_shots=3,
                    pace_delay_sec=0.20 * (int(job["pace_idx"]) % 4),
                )
                return job, res

            with ThreadPoolExecutor(max_workers=4) as pool:
                for job, rag_res in pool.map(_run_one_rag, staged_yt_jobs):
                    p_vec = job["p_vec"].copy()
                    final_picks = rag_res["picks"]
                    if rag_res.get("used_rag_llm"):
                        for p_it in final_picks:
                            ki = int(p_it["number"])
                            p_vec[ki] = min(
                                0.75,
                                max(float(p_vec[ki]), EXACT_LOTO27_PRIOR + 0.055 * float(p_it["weight"]) * 5.0),
                            )
                    idxs_yt = np.array([int(p["number"]) for p in final_picks], dtype=np.int32)
                    wts_yt = np.array([float(p["weight"]) for p in final_picks], dtype=np.float64)
                    reasons_yt = {int(p["number"]): f"{p['reason']}{job['suf_yt']}" for p in final_picks}
                    allocs_yt = _make_allocations(
                        idxs_yt, wts_yt, job["budget_yt"], p_vec, reasons_yt, job["is_surge"], job["event_tag"]
                    )
                    out[job["agent_id"]] = {
                        "probs_loto27": p_vec,
                        "allocations": allocs_yt,
                        "is_event_surge": job["is_surge"],
                        "event_tags": job["event_tag"],
                        "de2_pick": rag_res["de2_pick"],
                        "de3_pick": rag_res["de3_pick"],
                        "recovery_mult": job["rec_yt"],
                        "loss_streak": job["st_yt"],
                    }

        # ===================================================================
        # 19. bot_meta_adaptive (Controlled Self-Learning Online Bandit Council v1 — UNCHANGED)
        # Learns strictly from past settled draws (<= t-1) via shrinkage-guarded
        # EWMA over the 18 base bots & active event regimes, audited by Trọng tài v3!
        # ===================================================================
        peer_ids = [am.agent_id for am in AGENT_CATALOG if am.agent_id not in ("bot_meta_adaptive", "bot_meta_v2all")]
        name_map = {am.agent_id: am.display_name for am in AGENT_CATALOG}
        peer_ewma = self.meta_memory.get("peer_ewma") or {}
        regime_ewma = self.meta_memory.get("regime_ewma") or {}
        days_obs = int(self.meta_memory.get("days_observed", 0))

        raw_scores: dict[str, float] = {}
        peer_hr_est: dict[str, float] = {}
        for pid in peer_ids:
            st_p = peer_ewma.get(pid) or {}
            h_ov = float(st_p.get("hits", 0.0))
            tr_ov = float(st_p.get("trials", 0.0))
            # Bayesian shrinkage toward EXACT_LOTO27_PRIOR so lucky small samples never dominate
            ov_rate = (h_ov + 8.0 * EXACT_LOTO27_PRIOR) / (tr_ov + 8.0)

            reg_rates: list[float] = []
            for evc in active_ev_codes[:4]:
                ev_st = (regime_ewma.get(evc) or {}).get(pid)
                if ev_st and float(ev_st.get("trials", 0.0)) > 0.5:
                    reg_rates.append(
                        (float(ev_st["hits"]) + 5.0 * EXACT_LOTO27_PRIOR) / (float(ev_st["trials"]) + 5.0)
                    )
            reg_rate = float(np.mean(reg_rates)) if reg_rates else ov_rate
            blended_rate = 0.55 * ov_rate + 0.45 * reg_rate
            peer_hr_est[pid] = blended_rate
            raw_scores[pid] = blended_rate

        # Controlled softmax with exploration floor (>= 0.015 per peer)
        score_vals = np.array([raw_scores[pid] for pid in peer_ids], dtype=np.float64)
        logits = 14.0 * (score_vals - float(np.max(score_vals)))
        soft_w = np.exp(logits)
        soft_w /= float(np.sum(soft_w))
        soft_w = 0.80 * soft_w + 0.20 * (1.0 / len(peer_ids))  # controlled exploration floor
        peer_weights = {pid: float(w) for pid, w in zip(peer_ids, soft_w)}

        p_meta = np.zeros(100, dtype=np.float64)
        vote_meta = np.zeros(100, dtype=np.float64)
        supporters: dict[int, list[tuple[float, str]]] = {}
        de2_meta_votes: dict[str, float] = {}
        de3_meta_votes: dict[str, float] = {}
        for pid in peer_ids:
            pdec = out.get(pid)
            if not pdec:
                continue
            pw = peer_weights[pid]
            p_meta += pw * np.asarray(pdec["probs_loto27"], dtype=np.float64)
            for al in pdec.get("allocations", []):
                ki = int(al["number_str"])
                vote_meta[ki] += pw * (1.0 + 0.25 * float(al["prob_est"]))
                supporters.setdefault(ki, []).append((pw, name_map[pid]))
            d2_p = str(pdec.get("de2_pick", "00")).zfill(2)[-2:]
            d3_p = str(pdec.get("de3_pick", "000")).zfill(3)[-3:]
            de2_meta_votes[d2_p] = de2_meta_votes.get(d2_p, 0.0) + pw
            de3_meta_votes[d3_p] = de3_meta_votes.get(d3_p, 0.0) + pw

        p_meta = np.clip(p_meta, 0.02, 0.85)
        meta_rank_score = 0.55 * (p_meta - EXACT_LOTO27_PRIOR) + 0.45 * vote_meta
        top5_meta = np.argsort(meta_rank_score)[::-1][:5]
        meta_surge = bool(active_ev_codes) and days_obs >= 10
        budget_m, rec_m_meta, st_m_meta, suf_m_meta = _sizing_context(
            "bot_meta_adaptive", 0.036 if meta_surge else 0.03
        )
        top_mentors = sorted(peer_ids, key=lambda pid: peer_weights[pid], reverse=True)[:3]
        mentor_txt = ", ".join(f"{name_map[p]} ({peer_hr_est[p]*100:.1f}%)" for p in top_mentors[:2])
        reasons_meta: dict[int, str] = {}
        for k in top5_meta:
            ki = int(k)
            sup_sorted = sorted(supporters.get(ki, []), key=lambda x: x[0], reverse=True)
            sup_names = ", ".join(nm for _, nm in sup_sorted[:3]) or mentor_txt
            reasons_meta[ki] = (
                f"Tự học {days_obs} kỳ (Bandit shrinkage): đồng thuận từ {sup_names}; "
                f"nhóm dẫn đầu hiện tại: {mentor_txt}.{suf_m_meta}"
            )
        w_meta = np.maximum(0.15, vote_meta[top5_meta] + 0.15)
        meta_de2 = max(de2_meta_votes.items(), key=lambda kv: kv[1])[0] if de2_meta_votes else f"{int(top5_meta[0]):02d}"
        m_de3_cands = [(k, v) for k, v in de3_meta_votes.items() if k.endswith(meta_de2)]
        meta_de3 = max(m_de3_cands, key=lambda kv: kv[1])[0] if m_de3_cands else f"{top_de3_num[0]}{meta_de2}"
        meta_tag = f"META_LEARN_{days_obs}D" if days_obs > 0 else "META_WARMUP"
        out["bot_meta_adaptive"] = {
            "probs_loto27": p_meta,
            "allocations": _make_allocations(top5_meta, w_meta, budget_m, p_meta, reasons_meta, meta_surge, meta_tag),
            "is_event_surge": meta_surge,
            "event_tags": meta_tag,
            "de2_pick": meta_de2,
            "de3_pick": meta_de3,
            "recovery_mult": rec_m_meta,
            "loss_streak": st_m_meta,
            "learned_peer_weights": {p: round(peer_weights[p], 4) for p in top_mentors[:5]},
        }

        # Attach Dàn Đề (8–20 số) & Xiên 2 / Xiên 3 tickets to the first 19 Bots
        for am in AGENT_CATALOG:
            aid = am.agent_id
            if aid == "bot_meta_v2all":
                continue
            dec_b = out.get(aid)
            if not dec_b:
                continue
            dan_nums, dan_label, xien_tickets = build_bot_de_dan_and_xien(aid, dec_b, prev_gdb_num, wd_val)
            dec_b["de_dan_picks"] = dan_nums
            dec_b["de_dan_label"] = dan_label
            dec_b["xien_picks"] = xien_tickets

        # ===================================================================
        # 20. bot_meta_v2all (Self-Learning v2All — 5 Wallets × High-Profit Win-Days & Events)
        # Strictly causal (<= t-1): learns SEPARATELY for each of the 5 targets from the 19
        # other bots' high-profit winning days, reasoning methods & triggering EVT_* events!
        # ===================================================================
        _ensure_v2all_memory_schema(self.meta_v2all_memory)
        v2_peer_ids = [am.agent_id for am in AGENT_CATALOG if am.agent_id != "bot_meta_v2all"]
        v2_days_obs = int(self.meta_v2all_memory.get("days_observed", 0))
        v2_t_peer = self.meta_v2all_memory["target_peer_ewma"]
        v2_t_reg = self.meta_v2all_memory["target_regime_ewma"]
        v2_playbooks = self.meta_v2all_memory["high_profit_playbooks"]
        active_ev_set = set(active_ev_codes)

        def _v2all_target_weights(tk: str) -> tuple[dict[str, float], list[str], list[dict[str, Any]]]:
            prior = _META_TARGET_PRIOR[tk]
            k_sh = _META_TARGET_SHRINK_K[tk]
            tp_map = v2_t_peer.get(tk) or {}
            tr_map = v2_t_reg.get(tk) or {}
            pb_list = v2_playbooks.get(tk) or []

            # Match causal high-profit playbooks whose triggering events overlap today's active EVT_*
            matched_pbs: list[dict[str, Any]] = []
            pb_boost: dict[str, float] = {}
            for pb in pb_list:
                pb_evs = set(pb.get("events") or [])
                ov_ev = active_ev_set.intersection(pb_evs)
                if ov_ev or (not active_ev_set and not pb_evs):
                    matched_pbs.append(pb)
                    aid_pb = str(pb.get("agent_id", ""))
                    if aid_pb in v2_peer_ids:
                        pb_boost[aid_pb] = min(0.10, pb_boost.get(aid_pb, 0.0) + (0.045 if ov_ev else 0.02))

            raw_sc: dict[str, float] = {}
            for pid in v2_peer_ids:
                st_p = tp_map.get(pid) or {}
                w_ov = float(st_p.get("wins", 0.0))
                d_ov = float(st_p.get("days", 0.0))
                ps_ov = float(st_p.get("profit_score", 0.0))
                win_rate_ov = (w_ov + k_sh * prior) / (d_ov + k_sh)
                prof_bonus_ov = 0.25 * float(np.tanh(ps_ov / max(d_ov + 6.0, 6.0)))
                ov_val = win_rate_ov + prof_bonus_ov

                reg_vals: list[float] = []
                for evc in active_ev_codes[:4]:
                    est = (tr_map.get(evc) or {}).get(pid)
                    if est and float(est.get("days", 0.0)) > 0.5:
                        d_e = float(est["days"])
                        wr_e = (float(est["wins"]) + 0.6 * k_sh * prior) / (d_e + 0.6 * k_sh)
                        pb_e = 0.25 * float(np.tanh(float(est.get("profit_score", 0.0)) / max(d_e + 4.0, 4.0)))
                        reg_vals.append(wr_e + pb_e)
                reg_val = float(np.mean(reg_vals)) if reg_vals else ov_val
                raw_sc[pid] = 0.50 * ov_val + 0.50 * reg_val + pb_boost.get(pid, 0.0)

            vals = np.array([raw_sc[pid] for pid in v2_peer_ids], dtype=np.float64)
            logits_v2 = 10.0 * (vals - float(np.max(vals)))
            sw = np.exp(logits_v2)
            sw /= float(np.sum(sw))
            sw = 0.80 * sw + 0.20 * (1.0 / len(v2_peer_ids))
            w_map = {pid: float(w) for pid, w in zip(v2_peer_ids, sw)}
            top_p = sorted(v2_peer_ids, key=lambda p: w_map[p], reverse=True)
            return w_map, top_p, matched_pbs

        w_v2_lo, top_v2_lo, pb_v2_lo = _v2all_target_weights("lo2_nhay")
        w_v2_de2, top_v2_de2, pb_v2_de2 = _v2all_target_weights("de2")
        w_v2_de3, top_v2_de3, pb_v2_de3 = _v2all_target_weights("de3")
        w_v2_dan, top_v2_dan, pb_v2_dan = _v2all_target_weights("de_dan")
        w_v2_xien, top_v2_xien, pb_v2_xien = _v2all_target_weights("xien")

        # 20a. Lô 2 số (weighted by Lô high-profit + event-match peers)
        p_v2 = np.zeros(100, dtype=np.float64)
        vote_v2 = np.zeros(100, dtype=np.float64)
        sup_v2: dict[int, list[tuple[float, str]]] = {}
        for pid in v2_peer_ids:
            pdec = out.get(pid)
            if not pdec:
                continue
            pw = w_v2_lo[pid]
            p_v2 += pw * np.asarray(pdec["probs_loto27"], dtype=np.float64)
            for al in pdec.get("allocations", []):
                ki = int(al["number_str"])
                vote_v2[ki] += pw * (1.0 + 0.30 * float(al["prob_est"]))
                sup_v2.setdefault(ki, []).append((pw, name_map[pid]))
        p_v2 = np.clip(p_v2, 0.02, 0.85)
        v2_rank = 0.50 * (p_v2 - EXACT_LOTO27_PRIOR) + 0.50 * vote_v2
        top5_v2 = np.argsort(v2_rank)[::-1][:5]
        v2_surge = bool(active_ev_codes) and (len(pb_v2_lo) > 0 or v2_days_obs >= 10)
        budget_v2, rec_v2, st_v2, suf_v2 = _sizing_context("bot_meta_v2all", 0.038 if v2_surge else 0.031)
        lo_mentors = ", ".join(name_map[p] for p in top_v2_lo[:2])
        pb_lo_hint = (
            f" · khớp sổ tay lãi cao {pb_v2_lo[0]['draw_date']} ({pb_v2_lo[0]['display_name']} +{pb_v2_lo[0]['pnl_cb']:,.0f} cb)"
            if pb_v2_lo
            else ""
        )
        ev_label_v2 = ", ".join(active_ev_codes[:2]) if active_ev_codes else "ngày thường"
        reasons_v2: dict[int, str] = {}
        for k in top5_v2:
            ki = int(k)
            ss = sorted(sup_v2.get(ki, []), key=lambda x: x[0], reverse=True)
            s_names = ", ".join(nm for _, nm in ss[:3]) or lo_mentors
            reasons_v2[ki] = (
                f"v2All ({v2_days_obs} kỳ · {ev_label_v2}): học ngày thắng lãi cao từ {s_names} "
                f"(nhóm dẫn đầu Lô: {lo_mentors}{pb_lo_hint}).{suf_v2}"
            )
        w_v2_alloc = np.maximum(0.15, vote_v2[top5_v2] + 0.15)

        # 20b. Đề 2 số (weighted independently by `de2` high-profit + event peers!)
        de2_v2_votes: dict[str, float] = {}
        for pid in v2_peer_ids:
            pdec = out.get(pid)
            if pdec:
                d2p = str(pdec.get("de2_pick", "00")).zfill(2)[-2:]
                de2_v2_votes[d2p] = de2_v2_votes.get(d2p, 0.0) + w_v2_de2[pid]
        v2_de2 = max(de2_v2_votes.items(), key=lambda kv: kv[1])[0] if de2_v2_votes else f"{int(top5_v2[0]):02d}"

        # 20c. 3 càng Đề (weighted independently by `de3` high-profit + event peers!)
        de3_v2_votes: dict[str, float] = {}
        for pid in v2_peer_ids:
            pdec = out.get(pid)
            if pdec:
                d3p = str(pdec.get("de3_pick", "000")).zfill(3)[-3:]
                de3_v2_votes[d3p] = de3_v2_votes.get(d3p, 0.0) + w_v2_de3[pid]
        v2_de3_cands = [(k, v) for k, v in de3_v2_votes.items() if k.endswith(v2_de2)]
        if v2_de3_cands:
            v2_de3 = max(v2_de3_cands, key=lambda kv: kv[1])[0]
        else:
            # Take hundreds digit from top weighted de3 peer
            best_de3_peer = out.get(top_v2_de3[0]) or {}
            h_dig = str(best_de3_peer.get("de3_pick", top_de3_num)).zfill(3)[0]
            v2_de3 = f"{h_dig}{v2_de2}"

        # 20d. Dàn Đề 12 số (weighted independently by `de_dan` high-profit + event peers!)
        dan_votes: dict[str, float] = {}
        for pid in v2_peer_ids:
            pdec = out.get(pid)
            if not pdec:
                continue
            pw_d = w_v2_dan[pid]
            for dn in pdec.get("de_dan_picks") or []:
                dan_votes[dn] = dan_votes.get(dn, 0.0) + pw_d
        v2_dan_nums = sorted([k for k, _ in sorted(dan_votes.items(), key=lambda kv: kv[1], reverse=True)[:12]])
        if len(v2_dan_nums) < 8:
            v2_dan_nums = sorted(set(v2_dan_nums) | {f"{x:02d}" for x in _expand_bo_de_ints(int(v2_de2))})
        dan_mentors = ", ".join(name_map[p] for p in top_v2_dan[:2])
        pb_dan_hint = f" · playbook {pb_v2_dan[0]['draw_date']} (+{pb_v2_dan[0]['pnl_cb']:,.0f} cb)" if pb_v2_dan else ""
        v2_dan_label = f"Dàn Đề {len(v2_dan_nums)} số v2All (học ngày thắng lãi cao từ {dan_mentors}{pb_dan_hint} · {ev_label_v2})"

        # 20e. Xiên 2 & Xiên 3 (weighted independently by `xien` high-profit + event peers!)
        x2_votes: dict[str, float] = {}
        x3_votes: dict[str, float] = {}
        x_supporters: dict[str, list[tuple[float, str]]] = {}
        for pid in v2_peer_ids:
            pdec = out.get(pid)
            if not pdec:
                continue
            pw_x = w_v2_xien[pid]
            for tk_obj in pdec.get("xien_picks") or []:
                t_str = str(tk_obj.get("ticket", ""))
                if not t_str:
                    continue
                if tk_obj.get("kind") == "xien3" or len(t_str.split("-")) == 3:
                    x3_votes[t_str] = x3_votes.get(t_str, 0.0) + pw_x
                else:
                    x2_votes[t_str] = x2_votes.get(t_str, 0.0) + pw_x
                x_supporters.setdefault(t_str, []).append((pw_x, name_map[pid]))

        xien_mentors = ", ".join(name_map[p] for p in top_v2_xien[:2])
        pb_x_hint = f" · playbook {pb_v2_xien[0]['draw_date']} (+{pb_v2_xien[0]['pnl_cb']:,.0f} cb)" if pb_v2_xien else ""
        v2_xien_tickets: list[dict[str, Any]] = []
        for t_str, _ in sorted(x2_votes.items(), key=lambda kv: kv[1], reverse=True)[:3]:
            sups = ", ".join(nm for _, nm in sorted(x_supporters.get(t_str, []), key=lambda x: x[0], reverse=True)[:2]) or xien_mentors
            v2_xien_tickets.append(
                {
                    "ticket": t_str,
                    "kind": "xien2",
                    "weight": 0.28,
                    "reason": f"Xiên 2 v2All (1 ăn 17): học từ nhóm Xiên lãi cao [{sups}]{pb_x_hint} ({ev_label_v2}).",
                }
            )
        for t_str, _ in sorted(x3_votes.items(), key=lambda kv: kv[1], reverse=True)[:1]:
            sups = ", ".join(nm for _, nm in sorted(x_supporters.get(t_str, []), key=lambda x: x[0], reverse=True)[:2]) or xien_mentors
            v2_xien_tickets.append(
                {
                    "ticket": t_str,
                    "kind": "xien3",
                    "weight": 0.16,
                    "reason": f"Xiên 3 v2All (1 ăn 65): tổng hợp theo ngày thắng lãi cao [{sups}]{pb_x_hint} ({ev_label_v2}).",
                }
            )
        if not v2_xien_tickets:
            _, _, v2_xien_tickets = build_bot_de_dan_and_xien(
                "bot_meta_v2all",
                {"allocations": _make_allocations(top5_v2, w_v2_alloc, budget_v2, p_v2, reasons_v2, v2_surge, "V2ALL"), "de2_pick": v2_de2},
                prev_gdb_num,
                wd_val,
            )

        de2_mentors = ", ".join(name_map[p] for p in top_v2_de2[:2])
        de3_mentors = ", ".join(name_map[p] for p in top_v2_de3[:2])
        v2_tag = f"V2ALL_5W_{v2_days_obs}D" if v2_days_obs > 0 else "V2ALL_WARMUP"
        out["bot_meta_v2all"] = {
            "probs_loto27": p_v2,
            "allocations": _make_allocations(top5_v2, w_v2_alloc, budget_v2, p_v2, reasons_v2, v2_surge, v2_tag),
            "is_event_surge": v2_surge,
            "event_tags": v2_tag,
            "de2_pick": v2_de2,
            "de2_reason": f"Bạch thủ Đề v2All ({ev_label_v2}): học ngày thắng lãi cao từ {de2_mentors}" + (f" · playbook {pb_v2_de2[0]['draw_date']} (+{pb_v2_de2[0]['pnl_cb']:,.0f} cb)" if pb_v2_de2 else ""),
            "de3_pick": v2_de3,
            "de3_reason": f"3 càng Đề v2All ({ev_label_v2}): học ngày thắng lãi cao từ {de3_mentors}" + (f" · playbook {pb_v2_de3[0]['draw_date']} (+{pb_v2_de3[0]['pnl_cb']:,.0f} cb)" if pb_v2_de3 else ""),
            "de_dan_picks": v2_dan_nums,
            "de_dan_label": v2_dan_label,
            "xien_picks": v2_xien_tickets,
            "recovery_mult": rec_v2,
            "loss_streak": st_v2,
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
        f"Bảng tổng hợp đồng thuận {len(AGENT_CATALOG)} AI Bot (trọng số theo NAV & số Bot trùng). "
        f"5 số đồng thuận nhất: {nums_str} · Đề đồng thuận: {top_de2} (3C {top_de3})."
    )
    return board
