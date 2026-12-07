"""Zero-Touch Daily Pipeline Automation (17:00 Auto-Commit & 18:35 Auto-Update + Settle + Optional Alerts)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import requests
import yaml

from src.arena.db import connect_db, ensure_schema, get_db_path, record_pipeline_run
from src.arena.engine import commit_next_draw, settle_draw
from src.arena.llm_service import load_env_config
from src.arena.rule_dsl import invalidate_panel_cache
from src.data.collectors import fetch_latest_daily
from src.data.ingest import ingest_canonical_dataset
from src.data.validate import validate_canonical_dataset

VN_TZ = timezone(timedelta(hours=7))


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


def send_optional_alert(root: Path, text: str) -> dict[str, bool]:
    """Send optional Telegram / Discord alert if configured in .env; never raises."""
    load_env_config(root)
    sent = {"telegram": False, "discord": False}
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": text[:3900]},
                timeout=10,
            )
            sent["telegram"] = r.status_code == 200
        except Exception:
            pass

    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        try:
            r = requests.post(discord_url, json={"content": text[:1900]}, timeout=10)
            sent["discord"] = r.status_code in (200, 204)
        except Exception:
            pass
    return sent


def run_auto_commit(
    root: Path,
    for_date: str | None = None,
    fetch_external: bool = True,
    force: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    17:00 Zero-Touch Auto-Commit:
      - Idempotent: skips if `target_date` is already REVEALED (or already LOCKED when force=False).
      - Runs fast incremental commit_next_draw (all 19 bots × 5 wallets, parallel Gemini Few-Shot RAG).
      - Logs full audit trail to SQLite `pipeline_runs` and sends optional webhook summary.
    """
    t0 = time.perf_counter()
    target_db = db_path or get_db_path(root)
    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    last_draw_date = str(draws["draw_date"].iloc[-1])
    next_date = (datetime.strptime(last_draw_date, "%Y-%m-%d").date() + timedelta(days=1)).strftime("%Y-%m-%d")
    target_date = for_date or next_date

    conn = connect_db(target_db)
    ensure_schema(conn)
    existing = conn.execute("SELECT status, sha256_hash, committed_at FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
    if existing:
        st_ex = str(existing["status"])
        if st_ex == "REVEALED" or (st_ex == "LOCKED" and not force):
            detail = {
                "draw_date": target_date,
                "status": f"SKIPPED_ALREADY_{st_ex}",
                "sha256_hash": existing["sha256_hash"],
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            record_pipeline_run(conn, "auto_commit", target_date, detail["status"], detail)
            conn.close()
            return detail
    conn.close()

    try:
        res = commit_next_draw(root, for_date=target_date, fetch_external=fetch_external, db_path=target_db)
        elapsed = round(time.perf_counter() - t0, 2)
        res["elapsed_sec"] = elapsed
        conn2 = connect_db(target_db)
        record_pipeline_run(conn2, "auto_commit", target_date, "SUCCESS", res)
        conn2.close()
        send_optional_alert(
            root,
            f"[XSMB Arena 17:00] Đã khóa SHA-256 kỳ {target_date} ({res['n_agents_committed']} Bot × 5 ví, {elapsed}s)\n"
            f"SHA-256: {res['sha256_hash'][:24]}...",
        )
        return res
    except Exception as exc:
        err_detail = {"error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 2)}
        conn_e = connect_db(target_db)
        record_pipeline_run(conn_e, "auto_commit", target_date, "ERROR", err_detail)
        conn_e.close()
        raise


def _refresh_latest_draws(root: Path) -> dict[str, Any]:
    cfg_path = root / "configs" / "project.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    latest_end = now_vn().strftime("%Y-%m-%d")
    fetched = fetch_latest_daily(raw_dir, ketqua_url=cfg["sources"]["ketqua_url"])
    ingested = ingest_canonical_dataset(
        raw_dir,
        processed_dir,
        start_date=cfg["project"]["start_date"],
        end_date=max(cfg["project"]["end_date"], latest_end),
    )
    qa = validate_canonical_dataset(processed_dir)
    invalidate_panel_cache()
    return {"fetched": fetched, "ingest": ingested, "qa": qa}


def run_auto_settle(
    root: Path,
    draw_date: str | None = None,
    fetch_results: bool = True,
    max_retries: int = 3,
    retry_wait_sec: float = 20.0,
    auto_commit_next: bool = True,
    fetch_external_next: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    18:35 Zero-Touch Auto-Settle:
      - Finds the pending LOCKED commitment (or explicit `draw_date`).
      - Pulls latest real XSMB results (with retry if 18:35 result isn't live yet).
      - Runs exact 5-wallet + v3 Referee `settle_draw` & updates `bot_runtime_state`.
      - Optionally commits the next day's preview immediately after settlement.
    """
    t0 = time.perf_counter()
    target_db = db_path or get_db_path(root)
    conn = connect_db(target_db)
    ensure_schema(conn)

    target_date = draw_date
    if not target_date:
        today_str = now_vn().strftime("%Y-%m-%d")
        row = conn.execute(
            "SELECT draw_date FROM daily_commitments WHERE status = 'LOCKED' AND draw_date <= ? ORDER BY draw_date ASC LIMIT 1",
            (today_str,),
        ).fetchone()
        if not row:
            detail = {"status": "NO_PENDING_LOCKED_DRAW", "checked_at": now_vn().isoformat(timespec="seconds")}
            record_pipeline_run(conn, "auto_settle", None, "SKIPPED_NO_PENDING", detail)
            conn.close()
            return detail
        target_date = str(row["draw_date"])

    c_row = conn.execute("SELECT status, sha256_hash FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
    if c_row and c_row["status"] == "REVEALED":
        detail = {"draw_date": target_date, "status": "SKIPPED_ALREADY_REVEALED", "sha256_hash": c_row["sha256_hash"]}
        record_pipeline_run(conn, "auto_settle", target_date, "SKIPPED_ALREADY_REVEALED", detail)
        conn.close()
        return detail
    conn.close()

    refresh_info: dict[str, Any] | None = None
    has_draw = False
    attempts = max(1, int(max_retries))
    for att in range(1, attempts + 1):
        if fetch_results:
            try:
                refresh_info = _refresh_latest_draws(root)
            except Exception as exc:
                refresh_info = {"error": str(exc), "attempt": att}
        draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet")
        if not draws[draws["draw_date"] == target_date].empty:
            has_draw = True
            break
        if att < attempts and retry_wait_sec > 0:
            time.sleep(retry_wait_sec)

    if not has_draw:
        detail = {
            "draw_date": target_date,
            "status": "WAITING_FOR_XSMB_RESULT",
            "attempts": attempts,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        conn_w = connect_db(target_db)
        record_pipeline_run(conn_w, "auto_settle", target_date, "WAITING_RESULT", detail)
        conn_w.close()
        return detail

    try:
        settle_res = settle_draw(root, draw_date=target_date, db_path=target_db)
        next_commit_res: dict[str, Any] | None = None
        if auto_commit_next:
            next_d = (datetime.strptime(target_date, "%Y-%m-%d").date() + timedelta(days=1)).strftime("%Y-%m-%d")
            next_commit_res = run_auto_commit(
                root,
                for_date=next_d,
                fetch_external=fetch_external_next,
                force=False,
                db_path=target_db,
            )

        out = {
            "draw_date": target_date,
            "status": "SUCCESS",
            "settle": settle_res,
            "next_commit": next_commit_res,
            "refresh_qa": (refresh_info or {}).get("qa", {}).get("overall_status") if isinstance(refresh_info, dict) else None,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        conn_ok = connect_db(target_db)
        record_pipeline_run(conn_ok, "auto_settle", target_date, "SUCCESS", out)
        conn_ok.close()
        send_optional_alert(
            root,
            f"[XSMB Arena 18:35] Đã chấm kỳ {target_date} (G.ĐB {settle_res['gdb']})\n"
            f"{settle_res.get('commentary_headline', '')}",
        )
        return out
    except Exception as exc:
        err_detail = {"draw_date": target_date, "error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 2)}
        conn_e = connect_db(target_db)
        record_pipeline_run(conn_e, "auto_settle", target_date, "ERROR", err_detail)
        conn_e.close()
        raise


def run_zero_touch_daemon(
    root: Path,
    commit_hhmm: str = "17:00",
    settle_hhmm: str = "18:35",
    poll_seconds: int = 30,
) -> None:
    """
    Lightweight built-in UTC+7 scheduler daemon:
      - Triggers `run_auto_commit` once daily at `commit_hhmm` (default 17:00)
      - Triggers `run_auto_settle` once daily at `settle_hhmm` (default 18:35)
    """
    print(f"[Zero-Touch Daemon] Đang chạy theo giờ Việt Nam (UTC+7): Commit {commit_hhmm} | Settle {settle_hhmm}")
    ran_commit_day = ""
    ran_settle_day = ""
    while True:
        now = now_vn()
        today = now.strftime("%Y-%m-%d")
        hhmm = now.strftime("%H:%M")

        if hhmm >= commit_hhmm and hhmm < settle_hhmm and ran_commit_day != today:
            print(f"[{now.isoformat(timespec='seconds')}] Kích hoạt Auto-Commit cho {today}...")
            try:
                res = run_auto_commit(root, for_date=today, fetch_external=True)
                print("  -> Auto-Commit:", res.get("status"))
            except Exception as exc:
                print("  -> Auto-Commit lỗi:", exc)
            ran_commit_day = today

        if hhmm >= settle_hhmm and ran_settle_day != today:
            print(f"[{now.isoformat(timespec='seconds')}] Kích hoạt Auto-Settle cho {today}...")
            try:
                res = run_auto_settle(root, draw_date=today, fetch_results=True, max_retries=3, retry_wait_sec=30.0)
                print("  -> Auto-Settle:", res.get("status"))
                if res.get("status") in ("SUCCESS", "SKIPPED_ALREADY_REVEALED"):
                    ran_settle_day = today
            except Exception as exc:
                print("  -> Auto-Settle lỗi:", exc)
                ran_settle_day = today

        time.sleep(max(5, int(poll_seconds)))
