"""A0/A4/A5: Pre-registration hash lock, CV strategy freezing, and one-shot Hard Go/No-Go Gate."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.evaluation.ev_backtest import run_ev_backtest
from src.evaluation.multiyear_cv import load_panel_and_target, run_multiyear_cv
from src.evaluation.walk_forward import build_experts_for_target, run_walk_forward
from src.strategy.ev_kelly import PayoutSpec, load_payout_tables

REGISTRY_FIELDS = [
    "timestamp",
    "experiment_id",
    "phase",
    "target",
    "history_start",
    "eval_start",
    "eval_end",
    "eval_days",
    "e0_logloss",
    "ens_logloss",
    "delta_vs_e0",
    "paired_pvalue",
    "perm_pvalue",
    "ece",
    "hit_at_5",
    "hit_at_10",
    "lift_at_10",
    "notes",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def append_registry_row(registry_path: Path, row: dict[str, Any]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not registry_path.exists() or registry_path.stat().st_size == 0
    clean_row = {k: row.get(k, "") for k in REGISTRY_FIELDS}
    with registry_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(clean_row)


def _registry_has_marker(registry_path: Path, phase: str, marker: str) -> bool:
    if not registry_path.exists():
        return False
    with registry_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("phase") == phase and marker in str(r.get("notes", "")):
                return True
    return False


def record_preregistration_hash(root: Path, registry_path: Path | None = None) -> dict[str, str]:
    """Compute and log SHA-256 of configs/preregistration.yaml and configs/payouts.yaml BEFORE A2/A5."""
    prereg_path = root / "configs" / "preregistration.yaml"
    payouts_path = root / "configs" / "payouts.yaml"
    prereg_hash = sha256_file(prereg_path)
    payouts_hash = sha256_file(payouts_path)
    reg = registry_path or (root / "experiments" / "registry.csv")
    marker = f"prereg_sha256={prereg_hash[:16]}"
    if not _registry_has_marker(reg, "a0_preregistration_lock", marker):
        append_registry_row(
            reg,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "experiment_id": f"a0_prereg_{prereg_hash[:12]}",
                "phase": "a0_preregistration_lock",
                "target": "all_targets",
                "history_start": "2005-01-01",
                "eval_start": "2018-01-01",
                "eval_end": "2023-12-31",
                "eval_days": 0,
                "notes": f"{marker};payouts_sha256={payouts_hash[:16]}",
            },
        )
    return {"prereg_sha256": prereg_hash, "payouts_sha256": payouts_hash}


def freeze_strategies_from_cv(
    root: Path,
    history_start_date: str = "2005-01-01",
    include_gbdt: bool = True,
    registry_path: Path | None = None,
    frozen_path: Path | None = None,
) -> dict[str, Any]:
    """
    Step A3/A4: Run expanding CV strictly on 2018-2023 (<= 2023-12-31) for all targets,
    evaluate EV + Fractional Kelly on the 2 primary payout tables (traditional, near_fair),
    and freeze strategy definitions with SHA-256 hash BEFORE running the Hard Gate.
    """
    hashes = record_preregistration_hash(root, registry_path=registry_path)
    prereg = yaml.safe_load((root / "configs" / "preregistration.yaml").read_text(encoding="utf-8"))
    primary_tables, _ = load_payout_tables(root / "configs" / "payouts.yaml")
    kelly_cfg = prereg["kelly_risk_controls"]

    ev_targets: list[str] = list(prereg["ev_targets"])
    scan_only_targets: list[str] = list(prereg.get("scan_only_targets", []))
    cv_years = tuple(int(y) for y in prereg["cv_years"])

    cv_summaries: dict[str, Any] = {}
    cv_ev_results: list[dict[str, Any]] = []
    locked_strategies: list[dict[str, Any]] = []

    for target in ev_targets + scan_only_targets:
        cv_res = run_multiyear_cv(
            root=root,
            target=target,
            candidates=["e6", "e7"] if target == "de2" else None,
            meta_mode="eg",
            history_start_date=history_start_date,
            years=cv_years,
            include_gbdt=include_gbdt,
            return_predictions=True,
        )
        p_mat = cv_res.pop("p_ens_mat")
        y_mat = cv_res.pop("y_true_mat")
        draw_dates = cv_res.pop("draw_dates")
        cv_summaries[target] = cv_res

        if target not in ev_targets:
            continue

        prior_prob = float(cv_res["prior_prob"])
        for tname in prereg["primary_payout_tables"]:
            spec = primary_tables[tname][target]
            # Evaluate 3 pre-registered strategy templates on CV 2018-2023
            templates = [
                {
                    "strategy_id": f"{target}_{tname}_kelly_strict",
                    "target": target,
                    "payout_table": tname,
                    "mode": "ev_kelly",
                    "shrink_factor": 0.50,
                    "kelly_fraction": float(kelly_cfg["kelly_fraction"]),
                    "max_daily_risk": float(kelly_cfg["max_daily_risk_fraction"]),
                    "max_single_bet": float(kelly_cfg["max_single_bet_fraction"]),
                    "max_bets_per_day": 10 if target != "de3" else 5,
                    "stop_loss_drawdown": float(kelly_cfg["stop_loss_drawdown"]),
                    "top_k": 10 if target == "lo2_nhay" else (5 if target != "de3" else 1),
                    "history_start_date": history_start_date,
                },
                {
                    "strategy_id": f"{target}_{tname}_kelly_moderate",
                    "target": target,
                    "payout_table": tname,
                    "mode": "ev_kelly",
                    "shrink_factor": 0.75,
                    "kelly_fraction": float(kelly_cfg["kelly_fraction"]),
                    "max_daily_risk": float(kelly_cfg["max_daily_risk_fraction"]),
                    "max_single_bet": float(kelly_cfg["max_single_bet_fraction"]),
                    "max_bets_per_day": 10 if target != "de3" else 5,
                    "stop_loss_drawdown": float(kelly_cfg["stop_loss_drawdown"]),
                    "top_k": 10 if target == "lo2_nhay" else (5 if target != "de3" else 1),
                    "history_start_date": history_start_date,
                },
                {
                    "strategy_id": f"{target}_{tname}_topk_diag",
                    "target": target,
                    "payout_table": tname,
                    "mode": "fixed_topk",
                    "shrink_factor": 1.0,
                    "kelly_fraction": float(kelly_cfg["kelly_fraction"]),
                    "max_daily_risk": 0.01,
                    "max_single_bet": 0.01,
                    "max_bets_per_day": 10 if target == "lo2_nhay" else (5 if target != "de3" else 1),
                    "stop_loss_drawdown": float(kelly_cfg["stop_loss_drawdown"]),
                    "top_k": 10 if target == "lo2_nhay" else (5 if target != "de3" else 1),
                    "history_start_date": history_start_date,
                },
            ]
            # Run backtest on CV 2018-2023 and pick the best EV-gated Kelly + keep 1 transparent top_k diagnostic
            best_kelly = None
            best_kelly_score = -1e9
            for tpl in templates:
                bt = run_ev_backtest(
                    p_mat=p_mat,
                    y_mat=y_mat,
                    draw_dates=draw_dates,
                    prior_prob=prior_prob,
                    spec=spec,
                    mode=tpl["mode"],
                    kelly_fraction=tpl["kelly_fraction"],
                    max_daily_risk=tpl["max_daily_risk"],
                    max_single_bet=tpl["max_single_bet"],
                    max_bets_per_day=tpl["max_bets_per_day"],
                    shrink_factor=tpl["shrink_factor"],
                    top_k=tpl["top_k"],
                    stop_loss_drawdown=tpl["stop_loss_drawdown"],
                    n_permutations=500,
                    seed=42,
                )
                rec = {**tpl, "cv_2018_2023": bt}
                cv_ev_results.append(rec)
                if tpl["mode"] == "ev_kelly":
                    score = bt["net_roi"] if bt["n_bets"] > 0 else -0.5
                    if score > best_kelly_score:
                        best_kelly_score = score
                        best_kelly = tpl
                elif tpl["mode"] == "fixed_topk":
                    locked_strategies.append(tpl)
            if best_kelly is not None:
                locked_strategies.append(best_kelly)

    payload_for_hash = {
        "prereg_sha256": hashes["prereg_sha256"],
        "payouts_sha256": hashes["payouts_sha256"],
        "discovery_cutoff_date": prereg["discovery_cutoff_date"],
        "history_start_date": history_start_date,
        "include_gbdt": include_gbdt,
        "strategies": locked_strategies,
    }
    frozen_hash = sha256_json(payload_for_hash)
    frozen_doc = {
        **payload_for_hash,
        "frozen_sha256": frozen_hash,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "cv_summaries": cv_summaries,
        "cv_ev_results": cv_ev_results,
    }

    out_frozen = frozen_path or (root / "experiments" / "frozen_strategies.json")
    out_frozen.parent.mkdir(parents=True, exist_ok=True)
    out_frozen.write_text(json.dumps(frozen_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    reg = registry_path or (root / "experiments" / "registry.csv")
    marker = f"frozen_sha256={frozen_hash[:16]}"
    if not _registry_has_marker(reg, "a4_frozen_strategies_lock", marker):
        append_registry_row(
            reg,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "experiment_id": f"a4_freeze_{frozen_hash[:12]}",
                "phase": "a4_frozen_strategies_lock",
                "target": ",".join(ev_targets),
                "history_start": history_start_date,
                "eval_start": f"{cv_years[0]}-01-01",
                "eval_end": f"{cv_years[-1]}-12-31",
                "eval_days": int(cv_summaries[ev_targets[0]]["eval_days"]),
                "notes": f"{marker};prereg_sha256={hashes['prereg_sha256'][:16]};n_locked={len(locked_strategies)}",
            },
        )
    return frozen_doc


def run_hard_gate(
    root: Path,
    frozen_path: Path | None = None,
    registry_path: Path | None = None,
    out_json_path: Path | None = None,
    out_md_path: Path | None = None,
) -> dict[str, Any]:
    """
    Step A5: One-shot Hard Go/No-Go Gate on 2024 and 2025-2026 using frozen strategies strictly <= 2023-12-31.
    Refuses to run a second time for the same frozen_sha256 in registry.csv.
    """
    f_path = frozen_path or (root / "experiments" / "frozen_strategies.json")
    if not f_path.exists():
        raise FileNotFoundError(f"Frozen strategies file not found: {f_path}. Run freeze_strategies_from_cv first.")

    frozen = json.loads(f_path.read_text(encoding="utf-8"))
    check_payload = {
        "prereg_sha256": frozen["prereg_sha256"],
        "payouts_sha256": frozen["payouts_sha256"],
        "discovery_cutoff_date": frozen["discovery_cutoff_date"],
        "history_start_date": frozen["history_start_date"],
        "include_gbdt": frozen["include_gbdt"],
        "strategies": frozen["strategies"],
    }
    computed_hash = sha256_json(check_payload)
    if computed_hash != frozen["frozen_sha256"]:
        raise RuntimeError(
            f"Frozen strategies integrity check failed! File hash {frozen['frozen_sha256']} != {computed_hash}."
        )

    reg = registry_path or (root / "experiments" / "registry.csv")
    lock_marker = f"frozen_sha256={computed_hash[:16]}"
    if _registry_has_marker(reg, "a5_hard_gate", lock_marker):
        raise RuntimeError(
            f"Hard Gate already executed once for frozen_sha256={computed_hash[:16]}. "
            "Re-running on the same frozen hash is prohibited by anti-snooping lock."
        )

    prereg = yaml.safe_load((root / "configs" / "preregistration.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experts.yaml").read_text(encoding="utf-8"))
    primary_tables, sensitivity_specs = load_payout_tables(root / "configs" / "payouts.yaml")
    criteria = prereg["gate_criteria"]

    p1 = prereg["quasi_oos_periods"]["period_1"]
    p2 = prereg["quasi_oos_periods"]["period_2"]
    hist_start = frozen["history_start_date"]
    include_gbdt = bool(frozen["include_gbdt"])
    strategies: list[dict[str, Any]] = frozen["strategies"]
    n_locked = len(strategies)

    # Run strictly causal walk-forward ONCE per target over 2024-01-01 .. 2026-12-01
    targets_needed = sorted({s["target"] for s in strategies})
    wf_cache: dict[str, dict[str, Any]] = {}
    for target in targets_needed:
        X, y_target, feat_names, meta = load_panel_and_target(
            root, target=target, include_bridge_features=(target not in ("loto27", "gdb_last2"))
        )
        experts = build_experts_for_target(
            target=target,
            experts_cfg=exp_cfg["experts"],
            include_gbdt=include_gbdt,
            candidates=["e6", "e7"] if target == "de2" else None,
        )
        wf_res = run_walk_forward(
            X,
            y_target,
            meta,
            eval_start_date=p1["start"],
            eval_end_date=p2["end"],
            target=target,
            experts=experts,
            feat_names=feat_names,
            eta=float(exp_cfg["meta_learner"]["eta"]),
            alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
            meta_mode="eg",
            history_start_date=hist_start,
            use_calibration=False,
            return_predictions=True,
        )
        wf_cache[target] = wf_res

    gate_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    n_perm = int(criteria["n_permutations"])
    min_bets_period = int(criteria["min_bets_per_period"])
    max_adj_p = float(criteria["max_adjusted_permutation_pvalue"])

    for strat in strategies:
        target = strat["target"]
        tname = strat["payout_table"]
        spec = primary_tables[tname][target]
        wf = wf_cache[target]
        p_mat = wf["p_ens_mat"]
        y_mat = wf["y_true_mat"]
        dates = np.array(wf["draw_dates"])
        prior_prob = float(wf["prior_prob"])

        m1 = (dates >= p1["start"]) & (dates <= p1["end"])
        m2 = (dates >= p2["start"]) & (dates <= p2["end"])

        def _eval_slice(mask_arr: np.ndarray, sp: PayoutSpec, perms: int) -> dict[str, Any]:
            return run_ev_backtest(
                p_mat=p_mat[mask_arr],
                y_mat=y_mat[mask_arr],
                draw_dates=dates[mask_arr].tolist(),
                prior_prob=prior_prob,
                spec=sp,
                mode=strat["mode"],
                kelly_fraction=float(strat["kelly_fraction"]),
                max_daily_risk=float(strat["max_daily_risk"]),
                max_single_bet=float(strat["max_single_bet"]),
                max_bets_per_day=int(strat["max_bets_per_day"]),
                shrink_factor=float(strat["shrink_factor"]),
                top_k=int(strat["top_k"]),
                stop_loss_drawdown=float(strat["stop_loss_drawdown"]),
                n_permutations=perms,
                seed=42,
            )

        res_2024 = _eval_slice(m1, spec, perms=n_perm)
        res_2526 = _eval_slice(m2, spec, perms=n_perm)
        res_all = _eval_slice(m1 | m2, spec, perms=n_perm)

        adj_p = min(1.0, float(res_all["permutation_p"]) * n_locked)
        passed = bool(
            res_2024["n_bets"] >= min_bets_period
            and res_2526["n_bets"] >= min_bets_period
            and res_2024["net_roi"] > 0.0
            and res_2526["net_roi"] > 0.0
            and adj_p < max_adj_p
            and res_all["roi_drop_top1pct"] > 0.0
        )

        gate_rows.append(
            {
                "strategy_id": strat["strategy_id"],
                "target": target,
                "payout_table": tname,
                "mode": strat["mode"],
                "period_2024": res_2024,
                "period_2025_2026": res_2526,
                "combined_2024_2026": res_all,
                "raw_perm_p": float(res_all["permutation_p"]),
                "bonferroni_adj_perm_p": float(adj_p),
                "passed_gate": passed,
            }
        )

        # Sensitivity diagnostics (NOT used for gate PASS/FAIL)
        if strat["mode"] == "fixed_topk" or (strat["mode"] == "ev_kelly" and tname == "near_fair"):
            for vname, vspec in sensitivity_specs.items():
                if vspec.target != target:
                    continue
                s_all = _eval_slice(m1 | m2, vspec, perms=500)
                sensitivity_rows.append(
                    {
                        "strategy_id": strat["strategy_id"],
                        "sensitivity_variant": vname,
                        "target": target,
                        "cost": vspec.cost,
                        "payout_per_hit": vspec.payout_per_hit,
                        "baseline_ev_fraction": s_all["baseline_ev_fraction"],
                        "n_bets": s_all["n_bets"],
                        "net_roi": s_all["net_roi"],
                        "roi_drop_top1pct": s_all["roi_drop_top1pct"],
                        "raw_perm_p": s_all["permutation_p"],
                        "not_for_gate": True,
                    }
                )

    any_pass = any(r["passed_gate"] for r in gate_rows)
    verdict = {
        "verdict": "PASS" if any_pass else "FAIL",
        "next_branch": "Phase_C_Paper_Trading" if any_pass else "Phase_B_Product_Proposal",
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "prereg_sha256": frozen["prereg_sha256"],
        "payouts_sha256": frozen["payouts_sha256"],
        "frozen_sha256": computed_hash,
        "n_locked_strategies": n_locked,
        "n_passed_strategies": int(sum(1 for r in gate_rows if r["passed_gate"])),
        "gate_criteria": criteria,
        "target_wf_metrics_2024_2026": {
            t: {
                "eval_days": wf["eval_days"],
                "prior_prob": wf["prior_prob"],
                "mean_logloss": wf["mean_logloss"],
                "delta_vs_e0": wf["logloss_delta_vs_e0"],
                "perm_p_logloss": wf["permutation_logloss_pvalue"],
                "hit_at_5": wf["hit_at_5"],
                "lift_at_5": wf["lift_at_5"],
                "hit_at_10": wf["hit_at_10"],
                "lift_at_10": wf["lift_at_10"],
            }
            for t, wf in wf_cache.items()
        },
        "strategies_evaluated": gate_rows,
        "sensitivity_only_diagnostics": sensitivity_rows,
    }

    # Log to registry.csv (permanently locks this frozen_sha256)
    append_registry_row(
        reg,
        {
            "timestamp": verdict["executed_at"],
            "experiment_id": f"a5_gate_{computed_hash[:12]}",
            "phase": "a5_hard_gate",
            "target": ",".join(targets_needed),
            "history_start": hist_start,
            "eval_start": p1["start"],
            "eval_end": p2["end"],
            "eval_days": int(wf_cache[targets_needed[0]]["eval_days"]),
            "notes": f"verdict={verdict['verdict']};{lock_marker};prereg_sha256={frozen['prereg_sha256'][:16]};passed={verdict['n_passed_strategies']}/{n_locked}",
        },
    )

    j_path = out_json_path or (root / "experiments" / "reports" / "gate_verdict.json")
    j_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = out_md_path or (root / "experiments" / "reports" / "gate_verdict_report.md")
    lines = [
        f"# Phán quyết Cổng cứng A5 (2024 & 2025–2026): **{verdict['verdict']}**",
        "",
        f"- **Nhánh tiếp theo:** `{verdict['next_branch']}`",
        f"- **Mã băm đăng ký trước (`preregistration.yaml`):** `{frozen['prereg_sha256'][:16]}`",
        f"- **Mã băm chiến lược đã khóa (`frozen_strategies.json`):** `{computed_hash[:16]}`",
        f"- **Số chiến lược vượt đồng thời mọi điều kiện cổng:** **`{verdict['n_passed_strategies']} / {n_locked}`**",
        "",
        "## 1. Kết quả từng chiến lược trên 2 bảng tỷ lệ chính (`traditional` & `near_fair`)",
        "| Chiến lược | Mục tiêu | Bảng | Số lệnh (24 / 25–26) | ROI 2024 | ROI 2025–26 | ROI tổng | ROI bỏ top 1% | perm p (gốc / adj) | Min lift phát hiện (power 80%) | Cổng |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for r in gate_rows:
        r24 = r["period_2024"]
        r25 = r["period_2025_2026"]
        ra = r["combined_2024_2026"]
        mlift = ra["power_alpha01_power80"]["min_detectable_lift"]
        lines.append(
            f"| `{r['strategy_id']}` | `{r['target']}` | `{r['payout_table']}` | {r24['n_bets']} / {r25['n_bets']} | {r24['net_roi']*100:+.2f}% | {r25['net_roi']*100:+.2f}% | {ra['net_roi']*100:+.2f}% | {ra['roi_drop_top1pct']*100:+.2f}% | {r['raw_perm_p']:.4f} / {r['bonferroni_adj_perm_p']:.4f} | ×{mlift:.3f} | **{'PASS' if r['passed_gate'] else 'FAIL'}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Báo cáo độ nhạy (`sensitivity_only` — không dùng chấm cổng)",
            "| Chiến lược | Biến thể tỷ lệ | Nền EV | Số lệnh | Net ROI | ROI bỏ top 1% | raw perm p |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in sensitivity_rows:
        lines.append(
            f"| `{s['strategy_id']}` | `{s['sensitivity_variant']}` ({s['cost']}/{s['payout_per_hit']}) | {s['baseline_ev_fraction']*100:+.2f}% | {s['n_bets']} | {s['net_roi']*100:+.2f}% | {s['roi_drop_top1pct']*100:+.2f}% | {s['raw_perm_p']:.4f} |"
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return verdict
