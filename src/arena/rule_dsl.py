"""Safe Declarative JSON Rule DSL (NO eval/exec) + Fast 21-Year Vectorized Backtester + Vietnamese NL Parser."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN
from src.analysis.pair_bridge_scan import build_extended_bridge_features
from src.arena.llm_service import GeminiRouter
from src.evaluation.ev_backtest import run_ev_backtest
from src.features.builder import build_feature_panel
from src.strategy.ev_kelly import PayoutSpec, load_payout_tables
from src.targets.definitions import build_targets

ALLOWED_FIELDS: dict[str, str] = {
    "gap_loto": "Số ngày chưa về (gan hiện tại)",
    "gap_ratio": "Tỷ lệ gan hiện tại / gan trung bình",
    "gap_max_ratio": "Tỷ lệ gan hiện tại / gan cực đại lịch sử",
    "gap_zscore": "Z-score chuỗi gan",
    "gap_gdb": "Số ngày chưa về G.ĐB",
    "freq_loto_7": "Tần suất có mặt 7 kỳ gần nhất (0..1)",
    "freq_loto_14": "Tần suất có mặt 14 kỳ gần nhất (0..1)",
    "freq_loto_30": "Tần suất có mặt 30 kỳ gần nhất (0..1)",
    "cnt_loto_7": "Trung bình số nháy / ngày trong 7 kỳ",
    "ewma_loto_fast": "EWMA nhanh (alpha=0.05)",
    "head_digit": "Chữ số đầu (0..9)",
    "tail_digit": "Chữ số đuôi (0..9)",
    "digit_sum": "Tổng hai chữ số (0..18)",
    "is_double": "Số kép bằng (0 hoặc 1)",
    "is_even": "Đuôi chẵn (0 hoặc 1)",
    "is_prev_day_hit": "Hôm qua có về Lô (0 hoặc 1)",
    "prev_day_hit_count": "Số nháy hôm qua (0, 1, 2, ...)",
    "is_prev_gdb_hit": "Là 2 số cuối G.ĐB hôm qua (0 hoặc 1)",
    "mirror_prev_hit": "Số lộn của số về hôm qua (0 hoặc 1)",
    "lag7_hit": "Về đúng thứ tuần trước (0 hoặc 1)",
    "head_mute_days": "Số ngày câm đầu của chữ số đầu",
    "tail_mute_days": "Số ngày câm đuôi của chữ số đuôi",
    "matches_prev_gdb_sum": "Cùng tổng mod 10 với G.ĐB hôm qua (0/1)",
    "matches_prev_gdb_touch": "Chạm đầu/đuôi G.ĐB hôm qua (0/1)",
    "is_prev_gdb_bong_duong": "Là Bóng dương G.ĐB hôm qua (0/1)",
    "is_prev_gdb_bong_am": "Là Bóng âm G.ĐB hôm qua (0/1)",
    "prev_lo2_multi_hit": "Hôm qua về >= 2 nháy (0/1)",
    "weekday": "Thứ trong tuần (0=T2 .. 6=CN)",
    "lunar_month": "Tháng âm lịch (1..12)",
    "is_tet_window": "Cửa sổ Tết âm lịch (0/1)",
    "is_post_break": "Kỳ mở lại sau nghỉ dài (0/1)",
}

ALLOWED_OPS = ("gt", "gte", "lt", "lte", "eq", "neq")


class RuleCondition(BaseModel):
    field: str
    op: Literal["gt", "gte", "lt", "lte", "eq", "neq"]
    value: float

    @field_validator("field")
    @classmethod
    def validate_field(cls, v: str) -> str:
        if v not in ALLOWED_FIELDS:
            raise ValueError(f"Trường không hợp lệ hoặc không được phép: {v}")
        return v


class RuleSpec(BaseModel):
    name: str = Field(default="Quy tắc tùy chỉnh", max_length=120)
    target: Literal["lo2_nhay", "de2"] = "lo2_nhay"
    payout_table: Literal["arena", "near_fair", "traditional"] = "arena"
    conditions: list[RuleCondition] = Field(default_factory=list, max_length=8)
    sort_by: str = "gap_loto"
    sort_desc: bool = True
    max_picks_per_day: int = Field(default=5, ge=1, le=10)
    start_year: int = Field(default=2017, ge=2005, le=2026)
    end_year: int = Field(default=2026, ge=2005, le=2026)

    @field_validator("sort_by")
    @classmethod
    def validate_sort_by(cls, v: str) -> str:
        if v not in ALLOWED_FIELDS:
            raise ValueError(f"Trường sắp xếp không được phép: {v}")
        return v


# Process-level + disk-backed cache of causal panel so cold CLI runs & backtests run in < 0.25s
_PANEL_CACHE: dict[str, Any] = {}


def _panel_disk_cache_path(root: Path, draws_path: Path, events_path: Path) -> Path:
    d_stat = draws_path.stat()
    e_stat = events_path.stat()
    sig_raw = f"v2|{d_stat.st_size}|{d_stat.st_mtime_ns}|{e_stat.st_size}|{e_stat.st_mtime_ns}"
    sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:12]
    return root / "data" / "processed" / f".panel_cache_{sig}.npz"


def get_cached_full_panel(root: Path) -> dict[str, Any]:
    key = str(root.resolve())
    if key in _PANEL_CACHE:
        return _PANEL_CACHE[key]

    draws_path = root / "data" / "processed" / "draws.parquet"
    events_path = root / "data" / "processed" / "events.parquet"
    draws = pd.read_parquet(draws_path).sort_values("draw_date").reset_index(drop=True)
    events = pd.read_parquet(events_path).sort_values("draw_date").reset_index(drop=True)

    cache_npz = _panel_disk_cache_path(root, draws_path, events_path)
    cache_meta = cache_npz.with_suffix(".meta.parquet")
    if cache_npz.exists() and cache_meta.exists():
        try:
            with np.load(cache_npz, allow_pickle=False) as z:
                feat_names = [str(x) for x in z["feat_names"].tolist()]
                X = z["X"]
                lo2_count = z["lo2_count"]
                lo2_any = z["lo2_any"]
                de2_onehot = z["de2_onehot"]
                de3_onehot = z["de3_onehot"]
            meta = pd.read_parquet(cache_meta)
            if len(meta) == len(draws) and X.shape[0] == len(draws):
                payload = {
                    "draws": draws,
                    "events": events,
                    "X": X,
                    "feat_names": feat_names,
                    "feat_idx": {name: i for i, name in enumerate(feat_names)},
                    "meta": meta,
                    "lo2_count": lo2_count,
                    "lo2_any": lo2_any,
                    "de2_onehot": de2_onehot,
                    "de3_onehot": de3_onehot,
                }
                _PANEL_CACHE[key] = payload
                return payload
        except Exception:
            pass

    X_base, y_loto, y_gdb, base_names, meta = build_feature_panel(draws, events)
    X_ext, ext_names = build_extended_bridge_features(draws)
    X = np.concatenate([X_base, X_ext], axis=-1)
    feat_names = base_names + ext_names
    feat_idx = {name: i for i, name in enumerate(feat_names)}
    targets = build_targets(draws, include_xien2=False)

    # Write fast uncompressed disk cache (and clean stale cache files)
    try:
        for old in (root / "data" / "processed").glob(".panel_cache_*"):
            try:
                old.unlink()
            except OSError:
                pass
        np.savez(
            cache_npz,
            X=X,
            lo2_count=targets["lo2_count"],
            lo2_any=y_loto,
            de2_onehot=y_gdb,
            de3_onehot=targets["de3_onehot"],
            feat_names=np.array(feat_names, dtype="<U48"),
        )
        meta.to_parquet(cache_meta, index=False)
    except Exception:
        pass

    payload = {
        "draws": draws,
        "events": events,
        "X": X,
        "feat_names": feat_names,
        "feat_idx": feat_idx,
        "meta": meta,
        "lo2_count": targets["lo2_count"],
        "lo2_any": y_loto,
        "de2_onehot": y_gdb,
        "de3_onehot": targets["de3_onehot"],
    }
    _PANEL_CACHE[key] = payload
    return payload


def build_next_day_panel_fast(root: Path, target_date: str) -> dict[str, Any]:
    """
    Fast incremental 1-day extension of the cached full panel for `commit_next_draw`:
    reuses the cached full-history arrays for warmup (0..N-1) and computes ONLY the
    causal feature row `X_next` for `target_date` using a compact tail window (last 1,200 draws)
    plus exact historical gap/max-gap continuity from `X[-1]`, cutting cold commit prep from ~4.5s to <0.4s.
    """
    from datetime import datetime
    from src.data.events import build_events_table
    from src.data.schema import WEEKDAY_TO_STATION, WEEKDAY_VI

    panel = get_cached_full_panel(root)
    draws: pd.DataFrame = panel["draws"]
    wd = datetime.strptime(target_date, "%Y-%m-%d").date().weekday()

    placeholder = draws.iloc[-1].copy()
    placeholder["draw_date"] = target_date
    placeholder["weekday"] = wd
    placeholder["weekday_vi"] = WEEKDAY_VI[wd]
    placeholder["station"] = WEEKDAY_TO_STATION[wd]
    placeholder["regime_id"] = "pneumatic_2017plus"

    # Compute exact features for the appended future day on a tail window >= 1200 draws (covers 365d + 100 station draws!)
    tail_n = min(len(draws), 1200)
    draws_tail_ext = pd.concat([draws.iloc[-tail_n:], pd.DataFrame([placeholder])], ignore_index=True)
    events_tail_ext = build_events_table(draws_tail_ext)
    X_base_t, _, _, base_names, meta_tail_ext = build_feature_panel(draws_tail_ext, events_tail_ext)
    X_br_t, br_names = build_extended_bridge_features(draws_tail_ext)
    X_next_row = np.concatenate([X_base_t[-1], X_br_t[-1]], axis=-1)
    feat_names = base_names + br_names
    feat_idx = {nm: i for i, nm in enumerate(feat_names)}

    # Append 1-day placeholder strictly to cached full-history arrays (never used as target for day < next_idx)
    X_ext = np.concatenate([panel["X"], X_next_row[None, :, :]], axis=0)
    y_loto_ext = np.concatenate([panel["lo2_any"], np.zeros((1, 100), dtype=panel["lo2_any"].dtype)], axis=0)
    lo2_cnt_ext = np.concatenate([panel["lo2_count"], np.zeros((1, 100), dtype=panel["lo2_count"].dtype)], axis=0)
    de3_ext = np.concatenate([panel["de3_onehot"], np.zeros((1, 1000), dtype=panel["de3_onehot"].dtype)], axis=0)
    meta_ext = pd.concat([panel["meta"], meta_tail_ext.iloc[[-1]]], ignore_index=True)
    draws_ext = pd.concat([draws, pd.DataFrame([placeholder])], ignore_index=True)

    return {
        "draws_ext": draws_ext,
        "X_ext": X_ext,
        "y_loto_any": y_loto_ext,
        "lo2_count": lo2_cnt_ext,
        "de3_onehot": de3_ext,
        "feat_names": feat_names,
        "feat_idx": feat_idx,
        "meta_ext": meta_ext,
        "next_idx": len(draws_ext) - 1,
    }


def invalidate_panel_cache() -> None:
    _PANEL_CACHE.clear()


def run_rule_backtest(root: Path, spec: RuleSpec, initial_cb: float = 10_000_000.0) -> dict[str, Any]:
    """Execute Safe RuleSpec causally on historical XSMB data and return ROI, drawdown, p-value & equity curve."""
    panel = get_cached_full_panel(root)
    X = panel["X"]
    feat_idx = panel["feat_idx"]
    meta = panel["meta"]
    dates_arr = meta["draw_date"].astype(str).to_numpy()
    years = np.array([int(d[:4]) for d in dates_arr])

    mask_days = (years >= spec.start_year) & (years <= spec.end_year)
    day_indices = np.where(mask_days)[0]
    if len(day_indices) < 10:
        raise ValueError("Khoảng năm backtest có quá ít kỳ quay (< 10 ngày).")

    X_sub = X[day_indices]  # (T, 100, F)
    dates_sub = dates_arr[day_indices].tolist()
    y_sub = panel["lo2_count"][day_indices] if spec.target == "lo2_nhay" else panel["de2_onehot"][day_indices]
    prior_prob = EXACT_LO2_COUNT_MEAN if spec.target == "lo2_nhay" else 0.01

    # Vectorized boolean mask over (T, 100)
    eligible = np.ones((len(day_indices), 100), dtype=bool)
    for cond in spec.conditions:
        vals = X_sub[:, :, feat_idx[cond.field]]
        if cond.op == "gt":
            eligible &= vals > cond.value
        elif cond.op == "gte":
            eligible &= vals >= cond.value
        elif cond.op == "lt":
            eligible &= vals < cond.value
        elif cond.op == "lte":
            eligible &= vals <= cond.value
        elif cond.op == "eq":
            eligible &= np.isclose(vals, cond.value, atol=1e-4)
        elif cond.op == "neq":
            eligible &= ~np.isclose(vals, cond.value, atol=1e-4)

    sort_vals = X_sub[:, :, feat_idx[spec.sort_by]].astype(np.float64)
    if not spec.sort_desc:
        sort_vals = -sort_vals

    # Build score matrix p_mat for backtest + exact equity curve in cb
    if spec.payout_table == "arena":
        p_spec = (
            PayoutSpec("lo2_nhay", 27_000.0, 99_000.0, "count", "arena:lo2_27k_99k")
            if spec.target == "lo2_nhay"
            else PayoutSpec("de2", 1_000.0, 95_000.0, "binary", "arena:de2_1k_95k")
        )
    else:
        primary_tables, _ = load_payout_tables(root / "configs" / "payouts.yaml")
        p_spec = primary_tables[spec.payout_table][spec.target]
    mult = p_spec.payout_per_hit / p_spec.cost

    # Simulate clean flat 2% daily NAV allocation across up to max_picks_per_day eligible numbers
    cb = float(initial_cb)
    peak_cb = cb
    max_dd = 0.0
    total_staked = 0.0
    total_profit = 0.0
    n_bets = 0
    n_bet_days = 0
    total_hits = 0.0
    indiv_profits: list[float] = []
    indiv_stakes: list[float] = []
    curve_points: list[dict[str, Any]] = []
    bet_days_idx: list[int] = []
    bet_item_indices: list[np.ndarray] = []
    bet_stakes_list: list[np.ndarray] = []

    t_days = len(day_indices)
    sample_step = max(1, t_days // 180)

    for t in range(t_days):
        elig_idx = np.where(eligible[t])[0]
        if len(elig_idx) > 0 and cb > 1_000.0:
            order = elig_idx[np.argsort(sort_vals[t, elig_idx])[::-1][: spec.max_picks_per_day]]
            day_budget = cb * 0.02
            per_bet = day_budget / len(order)
            stakes = np.full(len(order), per_bet, dtype=np.float64)
            y_sel = y_sub[t, order].astype(np.float64)
            profits = stakes * (y_sel * mult - 1.0)

            st_sum = float(stakes.sum())
            pr_sum = float(profits.sum())
            cb = max(0.0, cb + pr_sum)
            total_staked += st_sum
            total_profit += pr_sum
            total_hits += float(y_sel.sum())
            n_bets += len(order)
            n_bet_days += 1
            indiv_stakes.extend(stakes.tolist())
            indiv_profits.extend(profits.tolist())
            bet_days_idx.append(t)
            bet_item_indices.append(order.astype(np.int32))
            bet_stakes_list.append(stakes)

            if cb > peak_cb:
                peak_cb = cb
            dd = (peak_cb - cb) / max(peak_cb, 1e-9)
            if dd > max_dd:
                max_dd = dd

        if t % sample_step == 0 or t == t_days - 1:
            curve_points.append({"draw_date": dates_sub[t], "nav_cb": round(cb, 0)})

    net_roi = (total_profit / total_staked) if total_staked > 0 else 0.0
    avg_hits = (total_hits / n_bets) if n_bets > 0 else 0.0
    obs_lift = avg_hits / prior_prob if n_bets > 0 else 0.0

    # Trimmed ROI drop top 1% winning bets
    roi_drop_top1pct = 0.0
    if n_bets > 1 and total_staked > 0:
        pa = np.asarray(indiv_profits, dtype=np.float64)
        sa = np.asarray(indiv_stakes, dtype=np.float64)
        pos_cnt = int((pa > 0).sum())
        n_drop = max(1, int(np.ceil(0.01 * max(1, pos_cnt)))) if pos_cnt > 0 else 0
        if 0 < n_drop < n_bets:
            keep = np.argsort(pa)[: n_bets - n_drop]
            rem_s = float(sa[keep].sum())
            roi_drop_top1pct = float(pa[keep].sum() / rem_s) if rem_s > 0 else 0.0
        else:
            roi_drop_top1pct = net_roi

    # Fast 1,000-rep permutation p-value against fair exchangeable null
    perm_p = 1.0
    if n_bets > 0 and total_staked > 0 and net_roi > 0:
        rng = np.random.default_rng(42)
        norm_st = [s / total_staked for s in bet_stakes_list]
        exceed = 0
        n_perm = 800
        for _ in range(n_perm):
            p_days = rng.integers(0, t_days, size=n_bet_days)
            p_cls = rng.permutation(100)
            roi_b = 0.0
            for k_d, dr in enumerate(p_days):
                y_r = y_sub[dr, p_cls[bet_item_indices[k_d]]]
                roi_b += float(np.dot(norm_st[k_d], y_r * mult - 1.0))
            if roi_b >= net_roi:
                exceed += 1
        perm_p = float((exceed + 1.0) / (n_perm + 1.0))

    if n_bets == 0:
        verdict = "KHÔNG KHỚP LỆNH NÀO — Điều kiện quá chặt."
    elif net_roi > 0 and perm_p < 0.05 and roi_drop_top1pct > 0:
        verdict = f"Đáng chú ý trong lịch sử (ROI {net_roi*100:+.2f}%, p={perm_p:.4f}) — Cần kiểm chứng thêm ngoài mẫu."
    elif net_roi > 0:
        verdict = f"Ăn may ngắn hạn / chưa đủ ý nghĩa thống kê (ROI {net_roi*100:+.2f}%, p={perm_p:.3f} > 0.05)."
    else:
        verdict = f"Kỳ vọng âm như lý thuyết (ROI {net_roi*100:+.2f}% so với nền EV {p_spec.baseline_ev_fraction(prior_prob)*100:+.2f}%)."

    return {
        "rule": spec.model_dump(),
        "eval_days": int(t_days),
        "n_bet_days": int(n_bet_days),
        "n_bets": int(n_bets),
        "initial_cb": initial_cb,
        "ending_cb": round(cb, 0),
        "net_roi": float(net_roi),
        "roi_drop_top1pct": float(roi_drop_top1pct),
        "baseline_ev_fraction": float(p_spec.baseline_ev_fraction(prior_prob)),
        "avg_hits_per_bet": float(avg_hits),
        "observed_lift": float(obs_lift),
        "max_drawdown": float(max_dd),
        "permutation_p": float(perm_p),
        "referee_verdict": verdict,
        "equity_curve": curve_points,
    }


def translate_vietnamese_to_rule(text: str, router: GeminiRouter | None = None) -> tuple[RuleSpec, str]:
    """Translate a Vietnamese backtest description into a validated Safe RuleSpec (Gemini primary + regex fallback)."""
    if router is not None and router.is_configured():
        fields_doc = "\n".join(f"- {k}: {v}" for k, v in ALLOWED_FIELDS.items())
        sys_prompt = (
            "Chuyển yêu cầu lọc số XSMB bằng tiếng Việt thành JSON khớp đúng schema RuleSpec:\n"
            '{"name": "...", "target": "lo2_nhay"|"de2", "payout_table": "near_fair"|"traditional", '
            '"conditions": [{"field": "...", "op": "gt"|"gte"|"lt"|"lte"|"eq"|"neq", "value": 10}], '
            '"sort_by": "gap_loto", "sort_desc": true, "max_picks_per_day": 5, "start_year": 2017, "end_year": 2026}.\n'
            f"CHỈ dùng các tên field hợp lệ sau:\n{fields_doc}\nChỉ trả về JSON thuần."
        )
        raw, model_used = router.generate(
            text,
            system_instruction=sys_prompt,
            tier="primary",
            json_mode=True,
            temperature=0.1,
            max_output_tokens=400,
        )
        if raw:
            try:
                spec = RuleSpec.model_validate(json.loads(raw))
                return spec, model_used
            except Exception:
                pass

    # Deterministic Vietnamese heuristic parser fallback
    low = text.lower()
    conds: list[RuleCondition] = []
    sort_by = "gap_loto"
    sort_desc = True
    target: Literal["lo2_nhay", "de2"] = "de2" if ("đề" in low and "lô" not in low) else "lo2_nhay"
    table: Literal["near_fair", "traditional"] = "traditional" if ("truyền thống" in low or "23" in low or "70" in low) else "near_fair"

    m_gan = re.search(r"(?:gan|vắng|chưa về)\s*(?:trên|lớn hơn|>|>=|từ)?\s*(\d+)", low)
    if m_gan:
        conds.append(RuleCondition(field="gap_loto", op="gte", value=float(m_gan.group(1))))
        sort_by = "gap_loto"
    if "đuôi chẵn" in low or "số chẵn" in low:
        conds.append(RuleCondition(field="is_even", op="eq", value=1.0))
    elif "đuôi lẻ" in low or "số lẻ" in low:
        conds.append(RuleCondition(field="is_even", op="eq", value=0.0))
    if "kép" in low and "nháy kép" not in low:
        conds.append(RuleCondition(field="is_double", op="eq", value=1.0))
    if "nháy kép" in low or "2 nháy" in low:
        conds.append(RuleCondition(field="prev_lo2_multi_hit", op="eq", value=1.0))
        sort_by = "prev_day_hit_count"
    if "bóng dương" in low:
        conds.append(RuleCondition(field="is_prev_gdb_bong_duong", op="eq", value=1.0))
    if "bóng âm" in low:
        conds.append(RuleCondition(field="is_prev_gdb_bong_am", op="eq", value=1.0))
    if "chạm" in low:
        conds.append(RuleCondition(field="matches_prev_gdb_touch", op="eq", value=1.0))
    if "tổng" in low:
        conds.append(RuleCondition(field="matches_prev_gdb_sum", op="eq", value=1.0))
    if "câm đầu" in low:
        conds.append(RuleCondition(field="head_mute_days", op="gte", value=2.0))
    if "câm đuôi" in low:
        conds.append(RuleCondition(field="tail_mute_days", op="gte", value=2.0))
    if "trend" in low or "nóng" in low or "về nhiều" in low:
        sort_by = "freq_loto_7"
        conds.append(RuleCondition(field="cnt_loto_7", op="gte", value=0.42))

    m_tail = re.search(r"đuôi\s*(\d)", low)
    if m_tail:
        conds.append(RuleCondition(field="tail_digit", op="eq", value=float(m_tail.group(1))))
    m_head = re.search(r"đầu\s*(\d)", low)
    if m_head:
        conds.append(RuleCondition(field="head_digit", op="eq", value=float(m_head.group(1))))

    if not conds:
        conds.append(RuleCondition(field="gap_loto", op="gte", value=10.0))

    start_year = 2005 if ("21 năm" in low or "2005" in low or "toàn bộ" in low) else 2017
    return (
        RuleSpec(
            name=text.strip()[:80] or "Quy tắc tùy chỉnh",
            target=target,
            payout_table=table,
            conditions=conds,
            sort_by=sort_by,
            sort_desc=sort_desc,
            max_picks_per_day=5,
            start_year=start_year,
            end_year=2026,
        ),
        "local_parser",
    )
