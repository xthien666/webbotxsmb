"""Multi-source XSMB data collectors (GitHub topics/xsmb, ketqua.net, minhngoc.net.vn, rongbachkim.com)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.data.schema import (
    GITHUB_CSV_TO_CANONICAL,
    KETQUA_ID_TO_COL,
    PRIZE_COLS,
    PRIZE_LENGTHS,
    infer_station_from_text,
    normalize_prize_value,
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
}

MINHNGOC_PRIZE_CLASSES: list[tuple[str, list[str]]] = [
    ("giaidb", ["gdb"]),
    ("giai1", ["g1"]),
    ("giai2", ["g2_1", "g2_2"]),
    ("giai3", ["g3_1", "g3_2", "g3_3", "g3_4", "g3_5", "g3_6"]),
    ("giai4", ["g4_1", "g4_2", "g4_3", "g4_4"]),
    ("giai5", ["g5_1", "g5_2", "g5_3", "g5_4", "g5_5", "g5_6"]),
    ("giai6", ["g6_1", "g6_2", "g6_3"]),
    ("giai7", ["g7_1", "g7_2", "g7_3", "g7_4"]),
]


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def _extract_ma_db_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return re.findall(r"\b\d{1,2}[A-Z]{2}\b", text.upper())


# ---------------------------------------------------------------------------
# 1. GitHub (topics/xsmb)
# ---------------------------------------------------------------------------

def fetch_github_xsmb(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download datasets from repositories tagged under github.com/topics/xsmb."""
    gh_dir = raw_dir / "github"
    gh_dir.mkdir(parents=True, exist_ok=True)
    session = _make_session()

    summary: dict[str, Any] = {"repos_metadata": None, "files": {}}

    # Save topic search snapshot from GitHub API
    meta_path = gh_dir / "topics_xsmb_repos.json"
    if force or not meta_path.exists():
        try:
            r = session.get(
                "https://api.github.com/search/repositories?q=topic:xsmb&sort=stars&per_page=30",
                headers={"Accept": "application/vnd.github+json"},
                timeout=20,
            )
            if r.ok:
                meta_path.write_text(r.text, encoding="utf-8")
                summary["repos_metadata"] = str(meta_path)
        except Exception as exc:
            summary["repos_metadata_error"] = str(exc)
    else:
        summary["repos_metadata"] = str(meta_path)

    targets = {
        "khiemdoan_xsmb.csv": "https://raw.githubusercontent.com/khiemdoan/vietnam-lottery-xsmb-analysis/main/data/xsmb.csv",
        "khiemdoan_xsmb.json": "https://raw.githubusercontent.com/khiemdoan/vietnam-lottery-xsmb-analysis/main/data/xsmb.json",
        "anhtuphi_xsmb.csv": "https://raw.githubusercontent.com/AnhTuPhi/xsmb-vietnam-lottery-analysis/master/data/xsmb.csv",
        "dangduycuong_xsmb_result.json": "https://raw.githubusercontent.com/dangduycuong/soi_cau_xsmb/main/xsmb_result.json",
        "itmanvn_results.json": "https://raw.githubusercontent.com/itmanvn/3cang/main/results.json",
    }

    for fname, url in targets.items():
        out_path = gh_dir / fname
        if not force and out_path.exists() and out_path.stat().st_size > 0:
            summary["files"][fname] = {"status": "cached", "bytes": out_path.stat().st_size}
            continue
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            out_path.write_bytes(r.content)
            summary["files"][fname] = {"status": "downloaded", "bytes": len(r.content)}
        except Exception as exc:
            summary["files"][fname] = {"status": "error", "error": str(exc)}

    # Parse primary GitHub CSV (khiemdoan / anhtuphi) into canonical raw parquet
    primary_csv = gh_dir / "khiemdoan_xsmb.csv"
    if not primary_csv.exists():
        primary_csv = gh_dir / "anhtuphi_xsmb.csv"

    if primary_csv.exists():
        df = pd.read_csv(primary_csv, dtype=str)
        out_df = pd.DataFrame()
        out_df["draw_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        for src_col, dst_col in GITHUB_CSV_TO_CANONICAL.items():
            exp_len = PRIZE_LENGTHS[dst_col]
            out_df[dst_col] = df[src_col].map(lambda v, el=exp_len: normalize_prize_value(v, el))
        out_df = out_df.dropna(subset=PRIZE_COLS).drop_duplicates(subset=["draw_date"]).sort_values("draw_date")
        out_df.to_parquet(gh_dir / "github_draws.parquet", index=False)
        summary["parsed_rows"] = int(len(out_df))
        summary["min_date"] = out_df["draw_date"].min()
        summary["max_date"] = out_df["draw_date"].max()

    return summary


# ---------------------------------------------------------------------------
# 2. ketqua.net (ketqua16.net)
# ---------------------------------------------------------------------------

def parse_ketqua_html(html: str) -> list[dict[str, Any]]:
    """Parse all result_tab_mb tables from a ketqua.net /so-ket-qua HTML page."""
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict[str, Any]] = []
    for table in soup.select("table#result_tab_mb"):
        date_el = table.select_one("#result_date")
        if not date_el:
            continue
        date_text = date_el.get_text(" ", strip=True)
        m = re.search(r"(\d{2})-(\d{2})-(\d{4})", date_text)
        if not m:
            continue
        dd, mm, yyyy = m.groups()
        draw_date = f"{yyyy}-{mm}-{dd}"
        weekday_raw = date_text.split("ngày")[0].strip() if "ngày" in date_text else ""

        record: dict[str, Any] = {
            "draw_date": draw_date,
            "weekday_raw": weekday_raw,
            "ma_db_raw": None,
        }
        rs8 = table.select_one("#rs_8_0")
        if rs8:
            raw_ma = rs8.get_text(strip=True).replace("\xa0", "").strip()
            if raw_ma:
                record["ma_db_raw"] = raw_ma

        valid = True
        for rs_id, col in KETQUA_ID_TO_COL.items():
            el = table.select_one(f"#{rs_id}")
            val = normalize_prize_value(el.get_text(strip=True) if el else None, PRIZE_LENGTHS[col])
            if val is None:
                valid = False
                break
            record[col] = val

        if valid:
            tokens = _extract_ma_db_tokens(record["ma_db_raw"])
            record["ma_db_codes"] = "-".join(tokens) if tokens else None
            record["ma_db_count"] = len(tokens)
            rows.append(record)
    return rows


def fetch_ketqua_net(
    raw_dir: Path,
    start_date: str = "2005-01-01",
    end_date: str = "2026-12-01",
    url: str = "https://ketqua16.net/so-ket-qua",
    batch_size: int = 300,
    delay_sec: float = 0.4,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch full historical XSMB from ketqua.net in 300-day POST batches."""
    kq_dir = raw_dir / "ketqua_net"
    html_dir = kq_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    session = _make_session()

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    cursor = datetime.strptime(end_date, "%Y-%m-%d").date()

    all_rows: dict[str, dict[str, Any]] = {}
    batches = 0
    errors: list[str] = []

    while cursor >= start_dt:
        batches += 1
        cursor_str = cursor.strftime("%d-%m-%Y")
        cache_file = html_dir / f"kq_{cursor.strftime('%Y-%m-%d')}_{batch_size}.html"

        html = ""
        if not force and cache_file.exists() and cache_file.stat().st_size > 10_000:
            html = cache_file.read_text(encoding="utf-8", errors="replace")
        else:
            for attempt in range(3):
                try:
                    resp = session.post(
                        url,
                        data={"code": "mb", "date": cursor_str, "count": str(batch_size), "dow": "7"},
                        headers={"Referer": url},
                        timeout=30,
                    )
                    resp.raise_for_status()
                    html = resp.text
                    cache_file.write_text(html, encoding="utf-8")
                    time.sleep(delay_sec)
                    break
                except Exception as exc:
                    if attempt == 2:
                        errors.append(f"{cursor_str}: {exc}")
                    time.sleep(1.0 + attempt)

        if not html:
            break

        parsed = parse_ketqua_html(html)
        if not parsed:
            break

        for row in parsed:
            if start_date <= row["draw_date"] <= end_date:
                all_rows[row["draw_date"]] = row

        oldest_str = min(r["draw_date"] for r in parsed)
        oldest_dt = datetime.strptime(oldest_str, "%Y-%m-%d").date()
        if oldest_dt <= start_dt:
            break
        next_cursor = oldest_dt - timedelta(days=1)
        if next_cursor >= cursor:
            break
        cursor = next_cursor

    df = pd.DataFrame(sorted(all_rows.values(), key=lambda r: r["draw_date"]))
    if not df.empty:
        df.to_parquet(kq_dir / "ketqua_draws.parquet", index=False)

    return {
        "batches": batches,
        "parsed_rows": int(len(df)),
        "min_date": df["draw_date"].min() if not df.empty else None,
        "max_date": df["draw_date"].max() if not df.empty else None,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 3. minhngoc.net.vn
# ---------------------------------------------------------------------------

def parse_minhngoc_html(html: str) -> tuple[list[dict[str, Any]], int]:
    """Parse result boxes and max page number from a Minh Ngoc monthly page."""
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict[str, Any]] = []

    for box in soup.select("div.box_kqxs"):
        tbl = box.select_one("table.bkqtinhmienbac")
        if not tbl:
            continue
        tngay = tbl.select_one("span.tngay")
        if not tngay:
            continue
        m_date = re.search(r"(\d{2})/(\d{2})/(\d{4})", tngay.get_text(" ", strip=True))
        if not m_date:
            continue
        dd, mm, yyyy = m_date.groups()
        draw_date = f"{yyyy}-{mm}-{dd}"

        thu_el = tbl.select_one("td.thu")
        weekday_raw = thu_el.get_text(" ", strip=True) if thu_el else ""

        ph_el = tbl.select_one("div.phathanh")
        phathanh_raw = ph_el.get_text(" ", strip=True) if ph_el else ""
        station_raw = infer_station_from_text(phathanh_raw)

        loaive_el = tbl.select_one("div.loaive_content")
        ma_source = loaive_el.get_text(" ", strip=True) if loaive_el else phathanh_raw
        tokens = _extract_ma_db_tokens(ma_source)

        record: dict[str, Any] = {
            "draw_date": draw_date,
            "weekday_raw": weekday_raw,
            "phathanh_raw": phathanh_raw,
            "station_raw": station_raw,
            "ma_db_codes": "-".join(tokens) if tokens else None,
            "ma_db_count": len(tokens),
        }

        valid = True
        for css_cls, cols in MINHNGOC_PRIZE_CLASSES:
            td = tbl.select_one(f"td.{css_cls}")
            divs = [d.get_text(strip=True) for d in td.select("div")] if td else []
            if len(divs) != len(cols):
                valid = False
                break
            for raw_val, col in zip(divs, cols):
                norm = normalize_prize_value(raw_val, PRIZE_LENGTHS[col])
                if norm is None:
                    valid = False
                    break
                record[col] = norm
            if not valid:
                break

        if valid:
            rows.append(record)

    page_nums = [int(m) for m in re.findall(r"[?&]page=(\d+)", html)]
    max_page = max(page_nums) if page_nums else 1
    return rows, max_page


def _fetch_minhngoc_month(
    year: int,
    month: int,
    html_dir: Path,
    base_url: str,
    delay_sec: float,
    force: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    session = _make_session()
    month_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    def get_page(page: int) -> str:
        cache_file = html_dir / f"mn_{year}_{month:02d}_p{page}.html"
        if not force and cache_file.exists() and cache_file.stat().st_size > 10_000:
            return cache_file.read_text(encoding="utf-8", errors="replace")
        params = {"mien": 2, "thu": 0, "ngay": 0, "thang": month, "nam": year}
        if page > 1:
            params["page"] = page
        for attempt in range(3):
            try:
                resp = session.get(base_url, params=params, timeout=25)
                resp.raise_for_status()
                cache_file.write_text(resp.text, encoding="utf-8")
                time.sleep(delay_sec)
                return resp.text
            except Exception as exc:
                if attempt == 2:
                    errors.append(f"{year}-{month:02d} p{page}: {exc}")
                time.sleep(1.0 + attempt)
        return ""

    html1 = get_page(1)
    if not html1:
        return month_rows, errors
    rows1, max_page = parse_minhngoc_html(html1)
    month_rows.extend(rows1)

    for page in range(2, min(max_page, 6) + 1):
        html_p = get_page(page)
        if not html_p:
            continue
        rows_p, _ = parse_minhngoc_html(html_p)
        month_rows.extend(rows_p)

    return month_rows, errors


def fetch_minhngoc(
    raw_dir: Path,
    start_year: int = 2005,
    end_year: int = 2026,
    base_url: str = "https://www.minhngoc.net.vn/tra-cuu-ket-qua-xo-so.html",
    max_workers: int = 4,
    delay_sec: float = 0.15,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch monthly paginated XSMB history from minhngoc.net.vn."""
    mn_dir = raw_dir / "minhngoc"
    html_dir = mn_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    today = date(2026, 12, 1)
    ym_pairs: list[tuple[int, int]] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            if date(y, m, 1) <= today:
                ym_pairs.append((y, m))

    all_rows: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_fetch_minhngoc_month, y, m, html_dir, base_url, delay_sec, force): (y, m)
            for y, m in ym_pairs
        }
        for fut in as_completed(futs):
            rows, errs = fut.result()
            errors.extend(errs)
            for row in rows:
                all_rows[row["draw_date"]] = row

    df = pd.DataFrame(sorted(all_rows.values(), key=lambda r: r["draw_date"]))
    if not df.empty:
        df.to_parquet(mn_dir / "minhngoc_draws.parquet", index=False)

    return {
        "months_requested": len(ym_pairs),
        "parsed_rows": int(len(df)),
        "min_date": df["draw_date"].min() if not df.empty else None,
        "max_date": df["draw_date"].max() if not df.empty else None,
        "errors": errors[:20],
        "error_count": len(errors),
    }


# ---------------------------------------------------------------------------
# 4. rongbachkim.com (best-effort HTTP snapshot, no anti-bot bypass)
# ---------------------------------------------------------------------------

def fetch_rongbachkim_snapshot(raw_dir: Path, base_url: str = "http://rongbachkim.com") -> dict[str, Any]:
    """Fetch public HTTP snapshot & daily cache pages from rongbachkim.com when reachable."""
    rbk_dir = raw_dir / "rongbachkim"
    rbk_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {"status": "unavailable", "files": []}
    try:
        proc = subprocess.run(
            [
                "curl.exe",
                "-s",
                "-L",
                "-m",
                "15",
                "-A",
                DEFAULT_HEADERS["User-Agent"],
                f"{base_url}/",
            ],
            capture_output=True,
            check=False,
        )
        html = proc.stdout.decode("utf-8", errors="replace")
        if proc.returncode == 0 and len(html) > 5000 and "rongbachkim" in html.lower():
            home_path = rbk_dir / "homepage.html"
            home_path.write_text(html, encoding="utf-8")
            result["status"] = "ok"
            result["files"].append(str(home_path))

            # Grab referenced static tknhanh / caudep cache snippet if listed
            for rel in re.findall(r"cache/(?:tknhanh|caudep)/[A-Za-z0-9_.-]+\.htm", html):
                sub = subprocess.run(
                    ["curl.exe", "-s", "-L", "-m", "10", "-A", DEFAULT_HEADERS["User-Agent"], f"{base_url}/{rel}"],
                    capture_output=True,
                    check=False,
                )
                txt = sub.stdout.decode("utf-8", errors="replace")
                if sub.returncode == 0 and len(txt) > 50 and "cloudflare" not in txt.lower():
                    out_p = rbk_dir / Path(rel).name
                    out_p.write_text(txt, encoding="utf-8")
                    result["files"].append(str(out_p))
        else:
            result["error"] = f"curl_rc={proc.returncode}, len={len(html)}"
    except Exception as exc:
        result["error"] = str(exc)

    (rbk_dir / "snapshot_meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 5. Fast incremental daily update (2 requests: ketqua.net + minhngoc homepage)
# ---------------------------------------------------------------------------

def fetch_latest_daily(
    raw_dir: Path,
    ketqua_url: str = "https://ketqua16.net/so-ket-qua",
    minhngoc_latest_url: str = "https://www.minhngoc.net.vn/ket-qua-xo-so/mien-bac.html",
    count: int = 14,
) -> dict[str, Any]:
    """Incrementally fetch the latest draws (2 requests total) and append to cached source parquets."""
    session = _make_session()
    summary: dict[str, Any] = {}
    today_str = datetime.now().strftime("%d-%m-%Y")

    # 1. ketqua.net latest
    kq_path = raw_dir / "ketqua_net" / "ketqua_draws.parquet"
    kq_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = session.post(
            ketqua_url,
            data={"code": "mb", "date": today_str, "count": str(count), "dow": "7"},
            headers={"Referer": ketqua_url},
            timeout=25,
        )
        resp.raise_for_status()
        new_rows = parse_ketqua_html(resp.text)
        if new_rows:
            df_new = pd.DataFrame(new_rows)
            if kq_path.exists():
                df_old = pd.read_parquet(kq_path)
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_merged = df_new
            df_merged = df_merged.drop_duplicates(subset=["draw_date"], keep="last").sort_values("draw_date")
            df_merged.to_parquet(kq_path, index=False)
            summary["ketqua_net"] = {"fetched": len(new_rows), "max_date": str(df_merged["draw_date"].max())}
    except Exception as exc:
        summary["ketqua_net"] = {"error": str(exc)}

    # 2. minhngoc homepage (7 latest draws)
    mn_path = raw_dir / "minhngoc" / "minhngoc_draws.parquet"
    mn_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp2 = session.get(minhngoc_latest_url, timeout=25)
        resp2.raise_for_status()
        mn_rows, _ = parse_minhngoc_html(resp2.text)
        if mn_rows:
            df_new = pd.DataFrame(mn_rows)
            if mn_path.exists():
                df_old = pd.read_parquet(mn_path)
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_merged = df_new
            df_merged = df_merged.drop_duplicates(subset=["draw_date"], keep="last").sort_values("draw_date")
            df_merged.to_parquet(mn_path, index=False)
            summary["minhngoc"] = {"fetched": len(mn_rows), "max_date": str(df_merged["draw_date"].max())}
    except Exception as exc:
        summary["minhngoc"] = {"error": str(exc)}

    return summary

