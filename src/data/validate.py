"""QA validation and Markdown report generation for canonical XSMB dataset."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS


def validate_canonical_dataset(processed_dir: Path) -> dict[str, Any]:
    """Validate draws.parquet and events.parquet and write qa_report.md."""
    draws = pd.read_parquet(processed_dir / "draws.parquet")
    events = pd.read_parquet(processed_dir / "events.parquet")

    issues: list[str] = []

    # 1. Uniqueness & ordering
    if draws["draw_date"].duplicated().any():
        issues.append("Duplicate draw_date rows detected in draws.parquet")
    if len(draws) != len(events):
        issues.append(f"Row count mismatch: draws={len(draws)} vs events={len(events)}")
    if not (events["as_of_date"] <= events["draw_date"]).all():
        issues.append("Found events where as_of_date > draw_date")

    # 2. Strict string length & digits check on all 27 prizes
    bad_lengths: dict[str, int] = {}
    for col in PRIZE_COLS:
        exp_len = PRIZE_LENGTHS[col]
        valid_mask = draws[col].astype(str).str.match(rf"^\d{{{exp_len}}}$")
        n_bad = int((~valid_mask).sum())
        if n_bad > 0:
            bad_lengths[col] = n_bad
            issues.append(f"Column {col} has {n_bad} malformed values")

    # 3. Missing calendar dates analysis
    d_min = datetime.strptime(draws["draw_date"].min(), "%Y-%m-%d").date()
    d_max = datetime.strptime(draws["draw_date"].max(), "%Y-%m-%d").date()
    present_set = set(draws["draw_date"].tolist())
    missing_dates: list[str] = []
    cur = d_min
    while cur <= d_max:
        ds = cur.strftime("%Y-%m-%d")
        if ds not in present_set:
            missing_dates.append(ds)
        cur += timedelta(days=1)

    # Group contiguous missing blocks
    missing_blocks: list[dict[str, Any]] = []
    for ds in missing_dates:
        dt = datetime.strptime(ds, "%Y-%m-%d").date()
        if missing_blocks and (dt - datetime.strptime(missing_blocks[-1]["end"], "%Y-%m-%d").date()).days == 1:
            missing_blocks[-1]["end"] = ds
            missing_blocks[-1]["days"] += 1
        else:
            missing_blocks.append({"start": ds, "end": ds, "days": 1})

    # 4. Regime & station counts
    regime_counts = draws["regime_id"].value_counts().to_dict()
    agreement_counts = draws["source_agreement"].value_counts().to_dict()
    station_mismatch_count = int((~draws["station_matches_weekday"]).sum())

    # Write QA report
    report_lines = [
        "# Báo cáo QA Dữ liệu XSMB (Pha 0)",
        "",
        f"- **Phạm vi ngày:** `{draws['draw_date'].min()}` → `{draws['draw_date'].max()}`",
        f"- **Tổng số kỳ quay hợp lệ:** `{len(draws):,}`",
        f"- **Tổng số ngày không quay (Tết / COVID / ngoại lệ):** `{len(missing_dates)}` ngày (chia thành `{len(missing_blocks)}` đợt)",
        f"- **Lỗi định dạng 27 giải:** `{len(bad_lengths)}` cột lỗi",
        f"- **Sai lệch đài quay theo thứ:** `{station_mismatch_count}` kỳ",
        f"- **Vi phạm as_of_date <= draw_date:** `{int((~(events['as_of_date'] <= events['draw_date'])).sum())}`",
        "",
        "## Phân bố giai đoạn (Regime)",
    ]
    for k, v in regime_counts.items():
        report_lines.append(f"- `{k}`: **{v:,}** kỳ")

    report_lines.extend(["", "## Đối chiếu đa nguồn (ketqua.net / minhngoc / github)"])
    for k, v in agreement_counts.items():
        report_lines.append(f"- `{k}`: **{v:,}** kỳ")

    report_lines.extend(["", "## Các đợt nghỉ dài >= 3 ngày (Tết Âm lịch / COVID-19)"])
    long_breaks = [b for b in missing_blocks if b["days"] >= 3]
    for b in long_breaks:
        report_lines.append(f"- `{b['start']}` → `{b['end']}` (**{b['days']}** ngày)")

    single_or_2day = [b for b in missing_blocks if b["days"] < 3]
    if single_or_2day:
        report_lines.extend(["", f"## Ngày trống lẻ 1–2 ngày ({len(single_or_2day)} đợt)"])
        for b in single_or_2day[:30]:
            report_lines.append(f"- `{b['start']}` → `{b['end']}` ({b['days']} ngày)")

    report_lines.extend(["", f"## Kết luận QA: **{'PASS' if not issues else 'FAIL'}**"])
    for iss in issues:
        report_lines.append(f"- [FAIL] {iss}")

    qa_path = processed_dir / "qa_report.md"
    qa_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "status": "PASS" if not issues else "FAIL",
        "issues": issues,
        "total_draws": int(len(draws)),
        "missing_days": len(missing_dates),
        "missing_blocks": len(missing_blocks),
        "qa_report_path": str(qa_path),
    }
