"""SQLite persistence layer for XSMB AI Randomness Arena (data/arena.db)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    category TEXT NOT NULL,
    sizing_rule TEXT NOT NULL,
    event_trigger_code TEXT NOT NULL,
    initial_cb REAL NOT NULL,
    current_cb REAL NOT NULL,
    peak_cb REAL NOT NULL,
    max_drawdown REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    bankrupt_date TEXT,
    description TEXT NOT NULL,
    weakness_note TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_commitments (
    draw_date TEXT PRIMARY KEY,
    committed_at TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    nonce TEXT NOT NULL,
    status TEXT NOT NULL,
    revealed_at TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draw_date TEXT NOT NULL,
    event_code TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    affected_numbers_json TEXT NOT NULL,
    severity REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_daily_events_date ON daily_events(draw_date);

CREATE TABLE IF NOT EXISTS daily_allocations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draw_date TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    number_str TEXT NOT NULL,
    alloc_cb REAL NOT NULL,
    hit_count INTEGER,
    gross_return_cb REAL,
    net_pnl_cb REAL,
    prob_est REAL NOT NULL,
    is_event_surge INTEGER NOT NULL DEFAULT 0,
    event_tags TEXT NOT NULL DEFAULT '',
    reasoning TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_alloc_date_agent ON daily_allocations(draw_date, agent_id);
CREATE INDEX IF NOT EXISTS idx_alloc_date_num ON daily_allocations(draw_date, target_kind, number_str);

CREATE TABLE IF NOT EXISTS daily_portfolio (
    draw_date TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    target_kind TEXT NOT NULL DEFAULT 'lo2_nhay',
    ending_cb REAL NOT NULL,
    daily_pnl_cb REAL NOT NULL,
    cumulative_roi REAL NOT NULL,
    max_drawdown REAL NOT NULL,
    v3_weight REAL NOT NULL,
    delta_logloss_30d REAL NOT NULL,
    paired_pvalue_all REAL NOT NULL,
    lift_at_10_30d REAL NOT NULL,
    hit_rate_30d REAL NOT NULL,
    hit_rate_all REAL NOT NULL,
    normal_hit_rate REAL NOT NULL,
    event_hit_rate REAL NOT NULL,
    event_days_count INTEGER NOT NULL DEFAULT 0,
    event_vs_normal_p REAL NOT NULL DEFAULT 1.0,
    referee_label TEXT NOT NULL,
    PRIMARY KEY (draw_date, agent_id, target_kind)
);
CREATE INDEX IF NOT EXISTS idx_port_agent ON daily_portfolio(agent_id, target_kind, draw_date);

CREATE TABLE IF NOT EXISTS daily_commentaries (
    draw_date TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_used TEXT NOT NULL,
    headline TEXT NOT NULL,
    summary_md TEXT NOT NULL,
    highlights_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS custom_user_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draw_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_predicted_boards (
    draw_date TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    station TEXT NOT NULL,
    prizes_json TEXT NOT NULL,
    heads_json TEXT NOT NULL,
    highlighted_json TEXT NOT NULL,
    summary_note TEXT NOT NULL,
    PRIMARY KEY (draw_date, agent_id)
);
CREATE INDEX IF NOT EXISTS idx_pred_boards_date ON daily_predicted_boards(draw_date);

CREATE TABLE IF NOT EXISTS daily_bot_probs (
    draw_date TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    probs_json TEXT NOT NULL,
    logloss REAL,
    hit_at_10 REAL,
    PRIMARY KEY (draw_date, agent_id)
);
CREATE INDEX IF NOT EXISTS idx_bot_probs_agent ON daily_bot_probs(agent_id, draw_date);

CREATE TABLE IF NOT EXISTS bot_runtime_state (
    agent_id TEXT PRIMARY KEY,
    updated_date TEXT NOT NULL,
    state_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    job_name TEXT NOT NULL,
    draw_date TEXT,
    status TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_at ON pipeline_runs(run_at DESC);

CREATE TABLE IF NOT EXISTS win_day_journal (
    draw_date TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    stake_cb REAL NOT NULL,
    gross_return_cb REAL NOT NULL,
    net_pnl_cb REAL NOT NULL,
    roi_day_pct REAL NOT NULL,
    is_big_win INTEGER NOT NULL DEFAULT 0,
    actual_gdb TEXT NOT NULL DEFAULT '',
    winning_picks_json TEXT NOT NULL,
    all_picks_json TEXT NOT NULL,
    reasoning_summary TEXT NOT NULL DEFAULT '',
    active_events_json TEXT NOT NULL DEFAULT '[]',
    days_gap_before_win INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (draw_date, agent_id, target_kind)
);
CREATE INDEX IF NOT EXISTS idx_win_journal_target ON win_day_journal(target_kind, draw_date DESC);
CREATE INDEX IF NOT EXISTS idx_win_journal_agent ON win_day_journal(agent_id, target_kind, draw_date DESC);
"""


def get_db_path(root: Path) -> Path:
    return root / "data" / "arena.db"


def connect_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=OFF;")
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def init_db(db_path: Path, reset: bool = False) -> sqlite3.Connection:
    if reset and db_path.exists():
        db_path.unlink()
    conn = connect_db(db_path)
    ensure_schema(conn)
    return conn


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def get_latest_settled_date(conn: sqlite3.Connection, target_kind: str = "lo2_nhay") -> str | None:
    row = conn.execute(
        "SELECT MAX(draw_date) AS max_d FROM daily_portfolio WHERE target_kind = ?",
        (target_kind,),
    ).fetchone()
    return str(row["max_d"]) if row and row["max_d"] else None


def get_latest_commitment_date(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT MAX(draw_date) AS max_d FROM daily_commitments").fetchone()
    return str(row["max_d"]) if row and row["max_d"] else None


def fetch_leaderboard(conn: sqlite3.Connection, target_kind: str = "lo2_nhay") -> list[dict[str, Any]]:
    latest_date = get_latest_settled_date(conn, target_kind=target_kind)
    if not latest_date:
        rows = conn.execute("SELECT * FROM agents ORDER BY current_cb DESC").fetchall()
        out = []
        for rank, r in enumerate(rows, start=1):
            d = dict(r)
            d["rank"] = rank
            d["draw_date"] = None
            d["ending_cb"] = d["current_cb"]
            d["cumulative_roi"] = (d["current_cb"] - d["initial_cb"]) / max(d["initial_cb"], 1.0)
            d["v3_weight"] = 1.0 / max(1, len(rows))
            d["referee_label"] = "Chưa có dữ liệu"
            out.append(d)
        return out

    sql = """
    SELECT a.*, p.draw_date, p.ending_cb, p.daily_pnl_cb, p.cumulative_roi,
           p.max_drawdown AS port_max_dd, p.v3_weight, p.delta_logloss_30d,
           p.paired_pvalue_all, p.lift_at_10_30d, p.hit_rate_30d, p.hit_rate_all,
           p.normal_hit_rate, p.event_hit_rate, p.event_days_count,
           p.event_vs_normal_p, p.referee_label
    FROM agents a
    LEFT JOIN daily_portfolio p
      ON a.agent_id = p.agent_id AND p.draw_date = ? AND p.target_kind = ?
    ORDER BY COALESCE(p.ending_cb, a.current_cb) DESC, a.agent_id ASC
    """
    rows = conn.execute(sql, (latest_date, target_kind)).fetchall()
    result: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        d = dict(r)
        d["rank"] = idx
        d["ending_cb"] = float(d["ending_cb"] if d["ending_cb"] is not None else d["current_cb"])
        d["daily_pnl_cb"] = float(d["daily_pnl_cb"] or 0.0)
        d["cumulative_roi"] = float(
            d["cumulative_roi"]
            if d["cumulative_roi"] is not None
            else (d["ending_cb"] - d["initial_cb"]) / max(d["initial_cb"], 1.0)
        )
        d["max_drawdown"] = float(d["port_max_dd"] if d["port_max_dd"] is not None else d["max_drawdown"])
        d["v3_weight"] = float(d["v3_weight"] if d["v3_weight"] is not None else 0.0)
        d["delta_logloss_30d"] = float(d["delta_logloss_30d"] or 0.0)
        d["paired_pvalue_all"] = float(d["paired_pvalue_all"] if d["paired_pvalue_all"] is not None else 1.0)
        d["lift_at_10_30d"] = float(d["lift_at_10_30d"] if d["lift_at_10_30d"] is not None else 1.0)
        d["hit_rate_30d"] = float(d["hit_rate_30d"] or 0.0)
        d["hit_rate_all"] = float(d["hit_rate_all"] or 0.0)
        d["normal_hit_rate"] = float(d["normal_hit_rate"] or 0.0)
        d["event_hit_rate"] = float(d["event_hit_rate"] or 0.0)
        d["event_days_count"] = int(d["event_days_count"] or 0)
        d["event_vs_normal_p"] = float(d["event_vs_normal_p"] if d["event_vs_normal_p"] is not None else 1.0)
        d["referee_label"] = d["referee_label"] or "Chờ phiên đầu tiên"
        result.append(d)
    return result


def fetch_daily_events(conn: sqlite3.Connection, draw_date: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT event_code, source_kind, title, detail, affected_numbers_json, severity "
        "FROM daily_events WHERE draw_date = ? ORDER BY severity DESC, id ASC",
        (draw_date,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["affected_numbers"] = json.loads(d.pop("affected_numbers_json") or "[]")
        out.append(d)
    return out


def save_bot_runtime_states(
    conn: sqlite3.Connection,
    updated_date: str,
    states: dict[str, dict[str, Any]],
) -> None:
    """Persist per-bot stateful memory (multi-day frames, martingale streak, Meta-Bot #19 bandit weights)."""
    ensure_schema(conn)
    for aid, st in states.items():
        conn.execute(
            "INSERT OR REPLACE INTO bot_runtime_state (agent_id, updated_date, state_json) VALUES (?, ?, ?)",
            (str(aid), str(updated_date), json.dumps(st, ensure_ascii=False)),
        )


def load_bot_runtime_states(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    ensure_schema(conn)
    rows = conn.execute("SELECT agent_id, updated_date, state_json FROM bot_runtime_state").fetchall()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        try:
            data = json.loads(r["state_json"] or "{}")
            if isinstance(data, dict):
                data["_updated_date"] = str(r["updated_date"])
                out[str(r["agent_id"])] = data
        except json.JSONDecodeError:
            continue
    return out


def record_pipeline_run(
    conn: sqlite3.Connection,
    job_name: str,
    draw_date: str | None,
    status: str,
    detail: dict[str, Any],
    run_at: str | None = None,
) -> None:
    from datetime import datetime

    ensure_schema(conn)
    ts = run_at or datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO pipeline_runs (run_at, job_name, draw_date, status, detail_json) VALUES (?, ?, ?, ?, ?)",
        (ts, str(job_name), draw_date, str(status), json.dumps(detail, ensure_ascii=False)),
    )
    conn.commit()


def fetch_pipeline_runs(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    ensure_schema(conn)
    rows = conn.execute(
        "SELECT id, run_at, job_name, draw_date, status, detail_json FROM pipeline_runs ORDER BY id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["detail"] = json.loads(d.pop("detail_json") or "{}")
        except json.JSONDecodeError:
            d["detail"] = {}
        out.append(d)
    return out


def fetch_win_drought_map(
    conn: sqlite3.Connection,
    target_kind: str | None = None,
) -> dict[Any, dict[str, Any]]:
    """
    Compute exact Win-Day & Drought stats ('bao ngày chưa thắng') across the full settled window:
      - If `target_kind` is given: returns {agent_id: {...}}
      - If `target_kind` is None: returns {(agent_id, target_kind): {...}}
    """
    ensure_schema(conn)
    settled_rows = conn.execute(
        "SELECT DISTINCT draw_date FROM daily_portfolio WHERE target_kind = 'lo2_nhay' ORDER BY draw_date ASC"
    ).fetchall()
    settled_dates = [str(r["draw_date"]) for r in settled_rows]
    n_settled = len(settled_dates)
    date_to_idx = {d: i for i, d in enumerate(settled_dates)}
    latest_idx = max(0, n_settled - 1)
    latest_date = settled_dates[-1] if settled_dates else None

    if target_kind:
        rows = conn.execute(
            """
            SELECT agent_id, target_kind, draw_date, net_pnl_cb, roi_day_pct, is_big_win
            FROM win_day_journal
            WHERE target_kind = ?
            ORDER BY draw_date ASC
            """,
            (target_kind,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT agent_id, target_kind, draw_date, net_pnl_cb, roi_day_pct, is_big_win
            FROM win_day_journal
            ORDER BY draw_date ASC
            """
        ).fetchall()

    grouped: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for r in rows:
        grouped.setdefault((str(r["agent_id"]), str(r["target_kind"])), []).append(r)

    agent_ids = [str(r["agent_id"]) for r in conn.execute("SELECT agent_id FROM agents").fetchall()]
    targets = [target_kind] if target_kind else ["lo2_nhay", "de2", "de3", "de_dan", "xien"]

    out: dict[Any, dict[str, Any]] = {}
    for aid in agent_ids:
        for tk in targets:
            wins = grouped.get((aid, tk), [])
            total_wins = len(wins)
            big_wins = sum(1 for w in wins if int(w["is_big_win"]) > 0)
            if total_wins > 0:
                last_w = wins[-1]
                last_win_date = str(last_w["draw_date"])
                last_win_pnl = float(last_w["net_pnl_cb"])
                last_idx = date_to_idx.get(last_win_date, latest_idx)
                days_since = max(0, latest_idx - last_idx)
                best_w = max(wins, key=lambda x: float(x["net_pnl_cb"]))
                best_pnl = float(best_w["net_pnl_cb"])
                best_date = str(best_w["draw_date"])
                avg_gap = round(n_settled / total_wins, 1) if n_settled > 0 else 0.0
                never_won = False
            else:
                last_win_date = None
                last_win_pnl = 0.0
                days_since = n_settled
                best_pnl = 0.0
                best_date = None
                avg_gap = None
                never_won = True

            stat = {
                "last_win_date": last_win_date,
                "last_win_pnl_cb": round(last_win_pnl, 0),
                "days_since_last_win": int(days_since),
                "never_won_in_window": never_won,
                "total_win_days": int(total_wins),
                "big_win_days": int(big_wins),
                "window_total_days": int(n_settled),
                "avg_days_between_wins": avg_gap,
                "best_win_pnl_cb": round(best_pnl, 0),
                "best_win_date": best_date,
                "latest_settled_date": latest_date,
            }
            out[aid if target_kind else (aid, tk)] = stat
    return out


def fetch_win_day_journal(
    conn: sqlite3.Connection,
    target_kind: str | None = None,
    agent_id: str | None = None,
    event_code: str | None = None,
    min_pnl_cb: float | None = None,
    only_big_wins: bool = False,
    limit: int = 60,
) -> list[dict[str, Any]]:
    """Query marked winning days with full predicted picks, reasoning, actual GDB, gap before win & active events."""
    ensure_schema(conn)
    clauses: list[str] = []
    params: list[Any] = []
    if target_kind and target_kind != "all":
        clauses.append("w.target_kind = ?")
        params.append(target_kind)
    if agent_id:
        clauses.append("w.agent_id = ?")
        params.append(agent_id)
    if min_pnl_cb is not None:
        clauses.append("w.net_pnl_cb >= ?")
        params.append(float(min_pnl_cb))
    if only_big_wins:
        clauses.append("w.is_big_win = 1")
    if event_code:
        clauses.append("w.active_events_json LIKE ?")
        params.append(f'%"{event_code}"%')

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
    SELECT w.*, a.display_name, a.category
    FROM win_day_journal w
    LEFT JOIN agents a ON a.agent_id = w.agent_id
    {where_sql}
    ORDER BY w.draw_date DESC, w.net_pnl_cb DESC
    LIMIT ?
    """
    params.append(int(limit))
    rows = conn.execute(sql, tuple(params)).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        for jf, key_out in (
            ("winning_picks_json", "winning_picks"),
            ("all_picks_json", "all_picks"),
            ("active_events_json", "active_events"),
        ):
            try:
                d[key_out] = json.loads(d.pop(jf) or "[]")
            except json.JSONDecodeError:
                d[key_out] = []
        d["is_big_win"] = bool(d.get("is_big_win", 0))
        out.append(d)
    return out


def fetch_event_win_breakdown(
    conn: sqlite3.Connection,
    target_kind: str = "all",
    agent_id: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate which EVT_* events appeared on winning days, alongside total winning pnl & big-win count."""
    ensure_schema(conn)
    clauses: list[str] = []
    params: list[Any] = []
    if target_kind and target_kind != "all":
        clauses.append("target_kind = ?")
        params.append(target_kind)
    if agent_id:
        clauses.append("agent_id = ?")
        params.append(agent_id)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT active_events_json, net_pnl_cb, is_big_win FROM win_day_journal {where_sql}",
        tuple(params),
    ).fetchall()

    stats: dict[str, dict[str, Any]] = {}
    for r in rows:
        try:
            evs = json.loads(r["active_events_json"] or "[]")
        except json.JSONDecodeError:
            evs = []
        pnl = float(r["net_pnl_cb"])
        bw = 1 if int(r["is_big_win"]) > 0 else 0
        if not evs:
            bucket = stats.setdefault(
                "NO_EVENT_NORMAL",
                {"event_code": "NO_EVENT_NORMAL", "title": "Ngày thường (không có sự kiện)", "win_count": 0, "big_win_count": 0, "total_pnl_cb": 0.0},
            )
            bucket["win_count"] += 1
            bucket["big_win_count"] += bw
            bucket["total_pnl_cb"] += pnl
            continue
        seen_codes: set[str] = set()
        for ev in evs:
            code = str(ev.get("code") or ev.get("event_code") or "")
            if not code or code in seen_codes:
                continue
            seen_codes.add(code)
            bucket = stats.setdefault(
                code,
                {"event_code": code, "title": str(ev.get("title") or code), "win_count": 0, "big_win_count": 0, "total_pnl_cb": 0.0},
            )
            bucket["win_count"] += 1
            bucket["big_win_count"] += bw
            bucket["total_pnl_cb"] += pnl

    out = list(stats.values())
    for item in out:
        item["total_pnl_cb"] = round(float(item["total_pnl_cb"]), 0)
        item["avg_pnl_cb"] = round(float(item["total_pnl_cb"]) / max(1, int(item["win_count"])), 0)
    out.sort(key=lambda x: (x["win_count"], x["total_pnl_cb"]), reverse=True)
    return out


