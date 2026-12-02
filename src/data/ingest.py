"""Cross-source ingestion and verification into canonical draws.parquet and events.parquet."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.events import build_events_table
from src.data.schema import (
    PNEUMATIC_START_DATE,
    PRIZE_COLS,
    PRIZE_LENGTHS,
    WEEKDAY_TO_STATION,
    WEEKDAY_VI,
    normalize_prize_value,
)


def _load_source_df(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    for col in PRIZE_COLS:
        exp_len = PRIZE_LENGTHS[col]
        df[col] = df[col].map(lambda v, el=exp_len: normalize_prize_value(v, el))
    df = df.dropna(subset=["draw_date"] + PRIZE_COLS).drop_duplicates(subset=["draw_date"])
    return df.set_index("draw_date", drop=False)


def ingest_canonical_dataset(
    raw_dir: Path,
    processed_dir: Path,
    start_date: str = "2005-01-01",
    end_date: str = "2026-12-01",
) -> dict[str, Any]:
    """Merge & cross-verify ketqua.net, minhngoc.net.vn, and GitHub xsmb datasets."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    kq_df = _load_source_df(raw_dir / "ketqua_net" / "ketqua_draws.parquet")
    mn_df = _load_source_df(raw_dir / "minhngoc" / "minhngoc_draws.parquet")
    gh_df = _load_source_df(raw_dir / "github" / "github_draws.parquet")

    all_dates: set[str] = set()
    for src in (kq_df, mn_df, gh_df):
        if src is not None:
            all_dates.update(d for d in src.index if start_date <= d <= end_date)

    sorted_dates = sorted(all_dates)
    canonical_rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for d in sorted_dates:
        kq_row = kq_df.loc[d] if (kq_df is not None and d in kq_df.index) else None
        mn_row = mn_df.loc[d] if (mn_df is not None and d in mn_df.index) else None
        gh_row = gh_df.loc[d] if (gh_df is not None and d in gh_df.index) else None

        # Choose primary prize vector: ketqua_net > minhngoc > github
        if kq_row is not None:
            primary_name = "ketqua_net"
            primary_row = kq_row
        elif mn_row is not None:
            primary_name = "minhngoc"
            primary_row = mn_row
        else:
            primary_name = "github"
            primary_row = gh_row

        # Cross-source prize equality check
        available: list[tuple[str, tuple[str, ...]]] = []
        for sname, srow in [("ketqua_net", kq_row), ("minhngoc", mn_row), ("github", gh_row)]:
            if srow is not None:
                available.append((sname, tuple(str(srow[c]) for c in PRIZE_COLS)))

        unique_vectors = {vec for _, vec in available}
        if len(available) == 3 and len(unique_vectors) == 1:
            agreement = "exact_3way"
        elif len(available) == 2 and len(unique_vectors) == 1:
            agreement = "exact_2way"
        elif len(available) == 1:
            agreement = "single_source"
        else:
            agreement = "mismatch"
            # If minhngoc and ketqua_net agree against github (or vice versa), prefer majority
            vec_counts: dict[tuple[str, ...], list[str]] = {}
            for sname, vec in available:
                vec_counts.setdefault(vec, []).append(sname)
            best_vec, best_sources = max(vec_counts.items(), key=lambda kv: (len(kv[1]), "ketqua_net" in kv[1]))
            diff_cols = [
                PRIZE_COLS[i]
                for i in range(len(PRIZE_COLS))
                if len({vec[i] for _, vec in available}) > 1
            ]
            mismatches.append(
                {
                    "draw_date": d,
                    "sources": ",".join(s for s, _ in available),
                    "majority_sources": ",".join(best_sources),
                    "diff_cols": ",".join(diff_cols),
                    "ketqua_gdb": kq_row["gdb"] if kq_row is not None else None,
                    "minhngoc_gdb": mn_row["gdb"] if mn_row is not None else None,
                    "github_gdb": gh_row["gdb"] if gh_row is not None else None,
                }
            )
            # Use majority row
            chosen_src = best_sources[0]
            primary_row = {"ketqua_net": kq_row, "minhngoc": mn_row, "github": gh_row}[chosen_src]
            primary_name = chosen_src

        dt_obj = datetime.strptime(d, "%Y-%m-%d").date()
        weekday = dt_obj.weekday()
        station_default = WEEKDAY_TO_STATION[weekday]
        station_mn = (
            str(mn_row["station_raw"])
            if (mn_row is not None and pd.notna(mn_row.get("station_raw")) and mn_row.get("station_raw"))
            else None
        )
        station = station_mn or station_default

        ma_db_codes = None
        ma_db_count = 0
        if kq_row is not None and pd.notna(kq_row.get("ma_db_codes")):
            ma_db_codes = str(kq_row["ma_db_codes"])
            ma_db_count = int(kq_row.get("ma_db_count") or 0)
        elif mn_row is not None and pd.notna(mn_row.get("ma_db_codes")):
            ma_db_codes = str(mn_row["ma_db_codes"])
            ma_db_count = int(mn_row.get("ma_db_count") or 0)

        rec: dict[str, Any] = {
            "draw_date": d,
            "weekday": weekday,
            "weekday_vi": WEEKDAY_VI[weekday],
            "station": station,
            "station_matches_weekday": (station == station_default),
            "regime_id": "pneumatic_2017plus" if d >= PNEUMATIC_START_DATE else "mechanical_pre2017",
            "ma_db_codes": ma_db_codes,
            "ma_db_count": ma_db_count,
            "primary_source": primary_name,
            "source_agreement": agreement,
            "source_count": len(available),
        }
        for c in PRIZE_COLS:
            rec[c] = str(primary_row[c])

        loto_list = [rec[c][-2:] for c in PRIZE_COLS]
        rec["loto_27"] = ",".join(loto_list)
        rec["gdb_last2"] = rec["gdb"][-2:]
        rec["gdb_head"] = int(rec["gdb_last2"][0])
        rec["gdb_tail"] = int(rec["gdb_last2"][1])
        canonical_rows.append(rec)

    draws_df = pd.DataFrame(canonical_rows)
    draws_path = processed_dir / "draws.parquet"
    draws_df.to_parquet(draws_path, index=False)

    events_df = build_events_table(draws_df)
    events_path = processed_dir / "events.parquet"
    events_df.to_parquet(events_path, index=False)

    mismatch_df = pd.DataFrame(mismatches)
    mismatch_path = processed_dir / "source_mismatches.csv"
    mismatch_df.to_csv(mismatch_path, index=False)

    return {
        "total_draws": int(len(draws_df)),
        "min_date": draws_df["draw_date"].min() if not draws_df.empty else None,
        "max_date": draws_df["draw_date"].max() if not draws_df.empty else None,
        "agreement_counts": draws_df["source_agreement"].value_counts().to_dict() if not draws_df.empty else {},
        "mismatch_count": int(len(mismatch_df)),
        "draws_path": str(draws_path),
        "events_path": str(events_path),
    }
