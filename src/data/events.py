"""Event and context table builder with strict as_of_date <= draw_date guarantees."""

from __future__ import annotations

from datetime import date
import pandas as pd
from lunardate import LunarDate

from src.data.schema import PRIZE_COLS


def _to_lunar_fields(d: date) -> tuple[int, int, bool]:
    ld = LunarDate.from_solar_date(d.year, d.month, d.day)
    is_tet = (ld.month == 12 and ld.day >= 25) or (ld.month == 1 and ld.day <= 10)
    return ld.month, ld.day, is_tet


def build_events_table(draws_df: pd.DataFrame) -> pd.DataFrame:
    """Build events.parquet from canonical draws_df without any look-ahead leakage."""
    df = draws_df.sort_values("draw_date").reset_index(drop=True)
    dates = pd.to_datetime(df["draw_date"]).dt.date

    rows: list[dict[str, object]] = []
    prev_date: date | None = None
    prev_loto_list: list[str] | None = None
    prev_loto_set: set[str] | None = None
    prev_gdb_last2: str | None = None

    for idx, row in df.iterrows():
        cur_date = dates.iloc[idx]
        loto_list = [str(row[c])[-2:] for c in PRIZE_COLS]
        loto_set = set(loto_list)
        gdb_last2 = str(row["gdb"])[-2:]

        days_since_prev = (cur_date - prev_date).days if prev_date is not None else 1
        is_post_break = days_since_prev >= 3
        is_covid_post_break = cur_date >= date(2020, 4, 23) and days_since_prev >= 10
        lunar_month, lunar_day, is_tet_window = _to_lunar_fields(cur_date)

        # Strictly lagged features from t-1 only (available as_of prev_date < cur_date)
        if prev_loto_list is not None:
            heads_present = {x[0] for x in prev_loto_list}
            tails_present = {x[1] for x in prev_loto_list}
            prev_head_mute_count = 10 - len(heads_present)
            prev_tail_mute_count = 10 - len(tails_present)
            counts: dict[str, int] = {}
            for num in prev_loto_list:
                counts[num] = counts.get(num, 0) + 1
            prev_multi_hit_count = sum(1 for c in counts.values() if c >= 2)
            prev_max_hits = max(counts.values())
            prev_gdb_is_double = prev_gdb_last2[0] == prev_gdb_last2[1]
            prev_unique_loto_count = len(prev_loto_set)
        else:
            prev_head_mute_count = 0
            prev_tail_mute_count = 0
            prev_multi_hit_count = 0
            prev_max_hits = 0
            prev_gdb_is_double = False
            prev_unique_loto_count = 0

        rows.append(
            {
                "draw_date": row["draw_date"],
                "as_of_date": row["draw_date"],  # known on or before draw day before draw time
                "weekday": int(row["weekday"]),
                "station": row["station"],
                "regime_id": row["regime_id"],
                "ma_db_count": int(row["ma_db_count"]) if pd.notna(row["ma_db_count"]) else 0,
                "solar_month": cur_date.month,
                "solar_day": cur_date.day,
                "solar_dayofyear": cur_date.timetuple().tm_yday,
                "lunar_month": lunar_month,
                "lunar_day": lunar_day,
                "is_tet_window": bool(is_tet_window),
                "days_since_prev_draw": int(days_since_prev),
                "is_post_break": bool(is_post_break),
                "is_covid_post_break": bool(is_covid_post_break),
                "prev_head_mute_count": int(prev_head_mute_count),
                "prev_tail_mute_count": int(prev_tail_mute_count),
                "prev_multi_hit_count": int(prev_multi_hit_count),
                "prev_max_hits": int(prev_max_hits),
                "prev_gdb_is_double": bool(prev_gdb_is_double),
                "prev_unique_loto_count": int(prev_unique_loto_count),
            }
        )

        prev_date = cur_date
        prev_loto_list = loto_list
        prev_loto_set = loto_set
        prev_gdb_last2 = gdb_last2

    return pd.DataFrame(rows)
