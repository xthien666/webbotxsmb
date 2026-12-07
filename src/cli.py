"""Command-line entrypoint for XSMB Adaptive Multi-Expert pipeline (Pha 0 - Pha 5)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.analysis.deep_signal_scan import run_deep_signal_scan
from src.analysis.pair_bridge_scan import run_pair_and_bridge_scan
from src.analysis.randomness_tests import audit_randomness
from src.analysis.three_digit_scan import run_three_digit_scan
from src.data.collectors import (
    fetch_github_xsmb,
    fetch_ketqua_net,
    fetch_latest_daily,
    fetch_minhngoc,
    fetch_rongbachkim_snapshot,
)
from src.data.ingest import ingest_canonical_dataset
from src.data.schema import WEEKDAY_TO_STATION, WEEKDAY_VI
from src.data.validate import validate_canonical_dataset
from src.evaluation.gate import freeze_strategies_from_cv, record_preregistration_hash, run_hard_gate
from src.evaluation.multiyear_cv import load_panel_and_target, run_multiyear_cv
from src.evaluation.null_audit import run_null_and_bias_audit
from src.evaluation.walk_forward import build_default_experts, build_experts_for_target, run_walk_forward
from src.features.builder import build_feature_panel
from src.meta.fixed_share import FixedShareHedge
from src.meta.selective import compute_daily_confidence
from src.strategy.ev_kelly import load_payout_tables, size_kelly_day


def _load_config(cfg_path: Path) -> dict:
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _config_fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    for rel in ["configs/project.yaml", "configs/experts.yaml"]:
        p = root / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _append_registry(registry_path: Path, row: dict[str, object]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
    write_header = not registry_path.exists() or registry_path.stat().st_size == 0
    with registry_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _summarize_wf(res: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in res.items() if k != "daily_df"}


def cmd_pha0(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    results: dict[str, object] = {}

    if "github" in sources:
        print("[Pha 0] Fetching GitHub topics/xsmb datasets...")
        results["github"] = fetch_github_xsmb(raw_dir, force=args.force)

    if "ketqua" in sources:
        print("[Pha 0] Fetching ketqua.net (2005-01-01 -> 2026-12-01)...")
        results["ketqua_net"] = fetch_ketqua_net(
            raw_dir,
            start_date=cfg["project"]["start_date"],
            end_date=cfg["project"]["end_date"],
            url=cfg["sources"]["ketqua_url"],
            force=args.force,
        )

    if "minhngoc" in sources:
        print(f"[Pha 0] Fetching minhngoc.net.vn ({args.mn_start_year} -> {args.mn_end_year})...")
        results["minhngoc"] = fetch_minhngoc(
            raw_dir,
            start_year=args.mn_start_year,
            end_year=args.mn_end_year,
            base_url=cfg["sources"]["minhngoc_month_url"],
            force=args.force,
        )

    if "rongbachkim" in sources:
        print("[Pha 0] Fetching rongbachkim.com HTTP snapshot (best-effort)...")
        results["rongbachkim"] = fetch_rongbachkim_snapshot(
            raw_dir,
            base_url=cfg["sources"]["rongbachkim_http_url"],
        )

    print("[Pha 0] Cross-verifying & ingesting canonical dataset...")
    results["ingest"] = ingest_canonical_dataset(
        raw_dir,
        processed_dir,
        start_date=cfg["project"]["start_date"],
        end_date=cfg["project"]["end_date"],
    )

    print("[Pha 0] Running QA validation...")
    results["qa"] = validate_canonical_dataset(processed_dir)

    summary_path = processed_dir / "pha0_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def cmd_pha1(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    draws_path = root / "data" / "processed" / "draws.parquet"
    out_report = root / "experiments" / "reports" / "pha1_randomness_audit.md"
    res = audit_randomness(draws_path, out_report, max_date=cfg["splits"]["validation_end"])
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_pha3(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    exp_cfg = _load_config(root / "configs" / "experts.yaml")

    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet")
    events = pd.read_parquet(root / "data" / "processed" / "events.parquet")
    X, y_loto, y_gdb, feat_names, meta = build_feature_panel(draws, events)

    y_target = y_loto if args.target == "loto27" else y_gdb
    eval_start = cfg["splits"]["validation_start"]
    eval_end = cfg["splits"]["validation_end"]
    max_w0 = float(cfg["selective_prediction_preregistered"]["max_w0_weight"])

    history_choices = (
        [("regime_b_2017plus", cfg["splits"]["train_start"]), ("full_2005plus", cfg["project"]["start_date"])]
        if args.compare_regimes
        else [("selected", args.history_start or cfg["splits"]["train_start"])]
    )

    all_summaries: dict[str, object] = {}
    prereg_thresholds: dict[str, dict[str, float]] = {}
    reports_dir = root / "experiments" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    meta_mode = args.meta_mode or str(exp_cfg["meta_learner"].get("mode", "eg"))
    cand_list = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    cand_tag = ("_" + "_".join(cand_list)) if cand_list else ""
    mode_tag = f"_{meta_mode}" if meta_mode != "hedge" else ""

    for label, hist_start in history_choices:
        experts = build_default_experts(target=args.target, experts_cfg=exp_cfg["experts"], candidates=cand_list)
        res = run_walk_forward(
            X,
            y_target,
            meta,
            eval_start_date=eval_start,
            eval_end_date=eval_end,
            target=args.target,
            experts=experts,
            feat_names=feat_names,
            eta=float(exp_cfg["meta_learner"]["eta"]),
            alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
            meta_mode=meta_mode,
            history_start_date=hist_start,
            use_calibration=not args.no_calibration,
            max_w0_weight=max_w0,
        )
        res["daily_df"].to_parquet(reports_dir / f"pha3_{args.target}_{label}{cand_tag}{mode_tag}_daily.parquet", index=False)
        summ = _summarize_wf(res)
        all_summaries[label] = summ
        prereg_thresholds[label] = res["fitted_selective_thresholds"]

        _append_registry(
            root / "experiments" / "registry.csv",
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "experiment_id": f"pha3_{args.target}_{label}{cand_tag}{mode_tag}",
                "phase": "pha3_validation",
                "target": args.target,
                "history_start": hist_start,
                "eval_start": eval_start,
                "eval_end": eval_end,
                "eval_days": res["eval_days"],
                "e0_logloss": f"{res['mean_logloss']['e0_uniform']:.6f}",
                "ens_logloss": f"{res['mean_logloss']['ensemble']:.6f}",
                "delta_vs_e0": f"{res['logloss_delta_vs_e0']:.6f}",
                "paired_pvalue": f"{res['paired_logloss_pvalue']:.5f}",
                "perm_pvalue": f"{res['permutation_logloss_pvalue']:.5f}",
                "ece": f"{res['ece']:.6f}",
                "hit_at_5": f"{res['hit_at_5']:.5f}",
                "hit_at_10": f"{res['hit_at_10']:.5f}",
                "lift_at_10": f"{res['lift_at_10']:.4f}",
                "notes": f"cfg={_config_fingerprint(root)};cal={not args.no_calibration};cand={','.join(cand_list) or 'core'};meta={meta_mode}",
            },
        )

    out_json = reports_dir / f"pha3_{args.target}{cand_tag}{mode_tag}_summary.json"
    out_json.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    thr_path = reports_dir / f"preregistered_thresholds_{args.target}{cand_tag}{mode_tag}.json"
    thr_path.write_text(json.dumps(prereg_thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2))


def cmd_pha4(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    exp_cfg = _load_config(root / "configs" / "experts.yaml")
    reports_dir = root / "experiments" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    meta_mode = args.meta_mode or str(exp_cfg["meta_learner"].get("mode", "eg"))
    cand_list = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    cand_tag = ("_" + "_".join(cand_list)) if cand_list else ""
    res = run_null_and_bias_audit(
        n_null_runs=args.null_runs,
        n_days=args.n_days,
        experts_cfg=exp_cfg["experts"],
        eta=float(exp_cfg["meta_learner"]["eta"]),
        alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
        meta_mode=meta_mode,
        candidates=cand_list,
    )
    (reports_dir / f"pha4_null_audit{cand_tag}_{meta_mode}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_pha5(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    exp_cfg = _load_config(root / "configs" / "experts.yaml")
    reports_dir = root / "experiments" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    lock_flag = root / "experiments" / f"lockbox_opened_{args.target}.json"
    if lock_flag.exists() and not args.allow_reopen:
        raise RuntimeError(
            f"Lockbox for {args.target} was already opened ({lock_flag}). "
            "To preserve strict out-of-sample discipline, pass --allow-reopen only intentionally."
        )

    meta_mode = args.meta_mode or str(exp_cfg["meta_learner"].get("mode", "eg"))
    cand_list = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    cand_tag = ("_" + "_".join(cand_list)) if cand_list else ""
    mode_tag = f"_{meta_mode}" if meta_mode != "hedge" else ""

    # Load pre-registered selective thresholds fitted strictly on Validation (2022-2023)
    thr_path = reports_dir / f"preregistered_thresholds_{args.target}{cand_tag}{mode_tag}.json"
    if not thr_path.exists():
        thr_path = reports_dir / f"preregistered_thresholds_{args.target}{cand_tag}.json"
    if not thr_path.exists():
        thr_path = reports_dir / f"preregistered_thresholds_{args.target}.json"
    prereg: dict[str, float] | None = None
    if thr_path.exists():
        thr_all = json.loads(thr_path.read_text(encoding="utf-8"))
        prereg = thr_all.get("regime_b_2017plus") or next(iter(thr_all.values()), None)

    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet")
    events = pd.read_parquet(root / "data" / "processed" / "events.parquet")
    X, y_loto, y_gdb, feat_names, meta = build_feature_panel(draws, events)
    y_target = y_loto if args.target == "loto27" else y_gdb

    hist_start = args.history_start or cfg["splits"]["train_start"]
    max_w0 = float(cfg["selective_prediction_preregistered"]["max_w0_weight"])

    lockboxes = [
        ("lockbox1_2024", cfg["splits"]["lockbox1_start"], cfg["splits"]["lockbox1_end"]),
        ("lockbox2_2025_2026", cfg["splits"]["lockbox2_start"], cfg["splits"]["lockbox2_end"]),
    ]

    results: dict[str, object] = {}
    for lb_name, lb_start, lb_end in lockboxes:
        experts = build_default_experts(target=args.target, experts_cfg=exp_cfg["experts"], candidates=cand_list)
        res = run_walk_forward(
            X,
            y_target,
            meta,
            eval_start_date=lb_start,
            eval_end_date=lb_end,
            target=args.target,
            experts=experts,
            feat_names=feat_names,
            eta=float(exp_cfg["meta_learner"]["eta"]),
            alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
            meta_mode=meta_mode,
            history_start_date=hist_start,
            use_calibration=not args.no_calibration,
            preregistered_thresholds=prereg,
            max_w0_weight=max_w0,
        )
        res["daily_df"].to_parquet(reports_dir / f"pha5_{args.target}_{lb_name}_daily.parquet", index=False)
        results[lb_name] = _summarize_wf(res)

        _append_registry(
            root / "experiments" / "registry.csv",
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "experiment_id": f"pha5_{args.target}_{lb_name}{cand_tag}{mode_tag}",
                "phase": lb_name,
                "target": args.target,
                "history_start": hist_start,
                "eval_start": lb_start,
                "eval_end": lb_end,
                "eval_days": res["eval_days"],
                "e0_logloss": f"{res['mean_logloss']['e0_uniform']:.6f}",
                "ens_logloss": f"{res['mean_logloss']['ensemble']:.6f}",
                "delta_vs_e0": f"{res['logloss_delta_vs_e0']:.6f}",
                "paired_pvalue": f"{res['paired_logloss_pvalue']:.5f}",
                "perm_pvalue": f"{res['permutation_logloss_pvalue']:.5f}",
                "ece": f"{res['ece']:.6f}",
                "hit_at_5": f"{res['hit_at_5']:.5f}",
                "hit_at_10": f"{res['hit_at_10']:.5f}",
                "lift_at_10": f"{res['lift_at_10']:.4f}",
                "notes": f"LOCKBOX_FINAL;cfg={_config_fingerprint(root)};cand={','.join(cand_list) or 'core'};meta={meta_mode}",
            },
        )

    lock_flag.write_text(
        json.dumps(
            {
                "opened_at": datetime.now().isoformat(timespec="seconds"),
                "target": args.target,
                "history_start": hist_start,
                "config_hash": _config_fingerprint(root),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_json = reports_dir / f"pha5_{args.target}_lockbox_summary.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def cmd_update_daily(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    latest_end = datetime.now().strftime("%Y-%m-%d")

    fetched = fetch_latest_daily(raw_dir, ketqua_url=cfg["sources"]["ketqua_url"])
    ingested = ingest_canonical_dataset(
        raw_dir,
        processed_dir,
        start_date=cfg["project"]["start_date"],
        end_date=max(cfg["project"]["end_date"], latest_end),
    )
    qa = validate_canonical_dataset(processed_dir)
    print(json.dumps({"fetched": fetched, "ingest": ingested, "qa": qa}, ensure_ascii=False, indent=2))


def cmd_predict_next(args: argparse.Namespace) -> None:
    """Produce strictly causal next-draw probability table, Top-10, and Selective Prediction verdict."""
    from datetime import timedelta
    import numpy as np
    from src.data.events import build_events_table

    root = Path(args.root).resolve()
    cfg = _load_config(root / "configs" / "project.yaml")
    exp_cfg = _load_config(root / "configs" / "experts.yaml")
    reports_dir = root / "experiments" / "reports"

    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    last_date_str = str(draws["draw_date"].iloc[-1])
    next_dt = datetime.strptime(last_date_str, "%Y-%m-%d").date() + timedelta(days=1)
    next_date_str = args.for_date or next_dt.strftime("%Y-%m-%d")
    target_dt = datetime.strptime(next_date_str, "%Y-%m-%d").date()
    wd = target_dt.weekday()

    # Append a placeholder future draw row whose prize values are NEVER used in features[t] (strictly <= t-1)
    placeholder = draws.iloc[-1].copy()
    placeholder["draw_date"] = next_date_str
    placeholder["weekday"] = wd
    placeholder["weekday_vi"] = WEEKDAY_VI[wd]
    placeholder["station"] = WEEKDAY_TO_STATION[wd]
    placeholder["regime_id"] = "pneumatic_2017plus"
    draws_ext = pd.concat([draws, pd.DataFrame([placeholder])], ignore_index=True)
    events_ext = build_events_table(draws_ext)

    X, y_loto, y_gdb, _, meta = build_feature_panel(draws_ext, events_ext)
    y_target = y_loto if args.target == "loto27" else y_gdb

    hist_start = args.history_start or cfg["splits"]["train_start"]
    mask = (meta["draw_date"] >= hist_start).to_numpy()
    X, y_target, meta = X[mask], y_target[mask], meta[mask].reset_index(drop=True)

    meta_mode = args.meta_mode or str(exp_cfg["meta_learner"].get("mode", "eg"))
    cand_list = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    experts = build_default_experts(target=args.target, experts_cfg=exp_cfg["experts"], candidates=cand_list)

    # Warmup up to 1 year before latest draw, then run live Hedge/EG weight tracking over last ~365 draws
    next_idx = len(meta) - 1
    track_start = max(120, next_idx - 365)
    for exp in experts:
        exp.warmup(X, y_target, meta, track_start)

    hedge = FixedShareHedge(
        expert_names=[e.name for e in experts],
        eta=float(exp_cfg["meta_learner"]["eta"]),
        alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
        mode=meta_mode,
    )
    for t in range(track_start, next_idx):
        ep = np.vstack([e.predict_day(X[t], meta.iloc[t], t, X_hist=X, y_hist=y_target, meta_hist=meta) for e in experts])
        hedge.update(ep, y_target[t])
        for e in experts:
            e.update_day(y_target[t], meta.iloc[t], t)

    # Predict next_idx strictly before seeing its outcome
    ep_next = np.vstack([e.predict_day(X[next_idx], meta.iloc[next_idx], next_idx, X_hist=X, y_hist=y_target, meta_hist=meta) for e in experts])
    p_ens = hedge.combine(ep_next)
    prior_prob = experts[0].prior_prob
    w0 = float(hedge.weights[0])
    conf = compute_daily_confidence(p_ens, w0, prior_prob, top_k=10)

    # Check pre-registered thresholds
    max_w0 = float(cfg["selective_prediction_preregistered"]["max_w0_weight"])
    thr_cov50 = 0.003
    for cand_file in [
        reports_dir / f"preregistered_thresholds_{args.target}_{'_'.join(cand_list)}_{meta_mode}.json",
        reports_dir / f"preregistered_thresholds_{args.target}.json",
    ]:
        if cand_file.exists():
            d_thr = json.loads(cand_file.read_text(encoding="utf-8"))
            sub_thr = d_thr.get("regime_b_2017plus") or next(iter(d_thr.values()), {})
            thr_cov50 = float(sub_thr.get("cov_50", thr_cov50))
            break

    signal_status = "CO_TIN_HIEU" if (w0 <= max_w0 and conf >= thr_cov50) else "NHIEU_CAO_BO_QUA"
    top_order = np.argsort(p_ens)[::-1]
    top10 = [{"number": f"{int(k):02d}", "prob": round(float(p_ens[k]), 6), "lift_vs_uniform": round(float(p_ens[k] / prior_prob), 4)} for k in top_order[:10]]

    out = {
        "last_observed_draw": last_date_str,
        "predict_for_date": next_date_str,
        "station": WEEKDAY_TO_STATION[wd],
        "weekday": WEEKDAY_VI[wd],
        "target": args.target,
        "meta_mode": meta_mode,
        "prior_prob": round(float(prior_prob), 6),
        "live_weights": {e.name: round(float(w), 5) for e, w in zip(experts, hedge.weights)},
        "confidence_score": round(float(conf), 6),
        "preregistered_cov50_threshold": round(float(thr_cov50), 6),
        "selective_verdict": signal_status,
        "top_10_ranked": top10,
    }
    out_path = reports_dir / f"predict_next_{args.target}_{next_date_str}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_scan_extended(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    hashes = record_preregistration_hash(root)
    draws_path = root / "data" / "processed" / "draws.parquet"
    reports_dir = root / "experiments" / "reports"
    res_3d = run_three_digit_scan(draws_path, reports_dir / "a2_three_digit_scan.md", max_date=args.max_date)
    res_pb_b = run_pair_and_bridge_scan(
        draws_path, reports_dir / "a2_pair_bridge_scan_regime_b.md", max_date=args.max_date, regime="pneumatic_2017plus"
    )
    res_pb_all = run_pair_and_bridge_scan(
        draws_path, reports_dir / "a2_pair_bridge_scan_all.md", max_date=args.max_date, regime="all"
    )
    summary = {
        "preregistration_hashes": hashes,
        "three_digit_scan": res_3d,
        "pair_bridge_regime_b": res_pb_b,
        "pair_bridge_all": res_pb_all,
    }
    (reports_dir / "a2_extended_scan_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "prereg_sha256": hashes["prereg_sha256"][:16],
                "f1_3d_unif_sig": res_3d["uniformity_bh_fdr_sig"],
                "f2_3d_inter_lag_sig": res_3d["interaction_lag_bh_fdr_sig"],
                "f3_xien2_sig_regime_b": res_pb_b["f3_xien2_bh_fdr_sig"],
                "f4_bridge_nhay_sig_regime_b": res_pb_b["f4_bridge_nhay_bh_fdr_sig"],
                "f4_bridge_de2_sig_regime_b": res_pb_b["f4_bridge_de2_bh_fdr_sig"],
                "f5_rules_sig_regime_b": res_pb_b["f5_rule_bh_fdr_sig"],
                "f3_xien2_sig_all": res_pb_all["f3_xien2_bh_fdr_sig"],
                "f4_bridge_nhay_sig_all": res_pb_all["f4_bridge_nhay_bh_fdr_sig"],
                "f5_rules_sig_all": res_pb_all["f5_rule_bh_fdr_sig"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_cv_targets(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    cands = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    res = run_multiyear_cv(
        root=root,
        target=args.target,
        candidates=cands or None,
        meta_mode="eg",
        history_start_date=args.history_start,
        include_gbdt=not args.no_gbdt,
    )
    out_path = root / "experiments" / "reports" / f"a3_cv_{args.target}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_ev_backtest(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    frozen = freeze_strategies_from_cv(
        root=root,
        history_start_date=args.history_start,
        include_gbdt=not args.no_gbdt,
    )
    table_filter = args.table
    filtered = [
        r for r in frozen["cv_ev_results"] if (table_filter == "all" or r["payout_table"] == table_filter)
    ]
    print(
        json.dumps(
            {
                "frozen_sha256": frozen["frozen_sha256"][:16],
                "prereg_sha256": frozen["prereg_sha256"][:16],
                "n_locked_strategies": len(frozen["strategies"]),
                "cv_ev_results": [
                    {
                        "strategy_id": r["strategy_id"],
                        "n_bets": r["cv_2018_2023"]["n_bets"],
                        "net_roi": round(r["cv_2018_2023"]["net_roi"], 5),
                        "roi_drop_top1pct": round(r["cv_2018_2023"]["roi_drop_top1pct"], 5),
                        "perm_p": round(r["cv_2018_2023"]["permutation_p"], 4),
                    }
                    for r in filtered
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_gate(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    verdict = run_hard_gate(root=root)
    print(
        json.dumps(
            {
                "verdict": verdict["verdict"],
                "next_branch": verdict["next_branch"],
                "frozen_sha256": verdict["frozen_sha256"][:16],
                "n_passed": f"{verdict['n_passed_strategies']}/{verdict['n_locked_strategies']}",
                "report": str(root / "experiments" / "reports" / "gate_verdict_report.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_paper_trade(args: argparse.Namespace) -> None:
    """Strictly causal paper-trading logger (zero real money) recorded before draw time."""
    from datetime import timedelta
    from src.analysis.pair_bridge_scan import build_extended_bridge_features
    from src.data.events import build_events_table
    from src.targets.definitions import build_targets

    root = Path(args.root).resolve()
    exp_cfg = _load_config(root / "configs" / "experts.yaml")
    primary_tables, _ = load_payout_tables(root / "configs" / "payouts.yaml")
    spec = primary_tables[args.table][args.target]

    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    last_date_str = str(draws["draw_date"].iloc[-1])
    next_dt = datetime.strptime(last_date_str, "%Y-%m-%d").date() + timedelta(days=1)
    next_date_str = args.for_date or next_dt.strftime("%Y-%m-%d")
    wd = int(datetime.strptime(next_date_str, "%Y-%m-%d").date().weekday())

    placeholder = draws.iloc[-1].copy()
    placeholder["draw_date"] = next_date_str
    placeholder["weekday"] = wd
    placeholder["weekday_vi"] = WEEKDAY_VI[wd]
    placeholder["station"] = WEEKDAY_TO_STATION[wd]
    placeholder["regime_id"] = "pneumatic_2017plus"
    draws_ext = pd.concat([draws, pd.DataFrame([placeholder])], ignore_index=True)
    events_ext = build_events_table(draws_ext)

    X_base, _, y_gdb, _, meta = build_feature_panel(draws_ext, events_ext)
    X_br, _ = build_extended_bridge_features(draws_ext)
    X = np.concatenate([X_base, X_br], axis=-1)

    if args.target == "de2":
        y_target = y_gdb
    else:
        t_dict = build_targets(draws_ext, include_xien2=(args.target == "xien2"))
        y_target = t_dict[{"lo2_nhay": "lo2_count", "de3": "de3_onehot", "xien2": "xien2_hit"}[args.target]]

    experts = build_experts_for_target(
        target=args.target,
        experts_cfg=exp_cfg["experts"],
        include_gbdt=not args.no_gbdt,
        candidates=["e6", "e7"] if args.target == "de2" else None,
    )
    next_idx = len(meta) - 1
    track_start = max(120, next_idx - 365)
    for exp in experts:
        exp.warmup(X, y_target, meta, track_start)

    loss_kind = "poisson" if experts[0].output_kind == "count" else "binary"
    hedge = FixedShareHedge(
        expert_names=[e.name for e in experts],
        eta=float(exp_cfg["meta_learner"]["eta"]),
        alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
        mode="eg",
        loss_kind=loss_kind,
    )
    for t in range(track_start, next_idx):
        ep = np.vstack([e.predict_day(X[t], meta.iloc[t], t, X_hist=X, y_hist=y_target, meta_hist=meta) for e in experts])
        hedge.update(ep, y_target[t])
        for e in experts:
            e.update_day(y_target[t], meta.iloc[t], t)

    ep_next = np.vstack(
        [e.predict_day(X[next_idx], meta.iloc[next_idx], next_idx, X_hist=X, y_hist=y_target, meta_hist=meta) for e in experts]
    )
    p_ens = hedge.combine(ep_next)
    idx, stakes = size_kelly_day(
        p_ens,
        prior_prob=experts[0].prior_prob,
        spec=spec,
        bankroll=1.0,
        kelly_fraction=0.20,
        max_daily_risk=0.02,
        max_single_bet=0.01,
        shrink_factor=0.50,
    )

    csv_path = root / "experiments" / "paper_trades.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["logged_at", "for_date", "station", "target", "payout_table", "status", "selected_indices", "stakes_frac", "total_stake_frac", "top_pred_value"]
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "for_date": next_date_str,
        "station": WEEKDAY_TO_STATION[wd],
        "target": args.target,
        "payout_table": args.table,
        "status": "BET_SIMULATED" if len(idx) > 0 else "ABSTAIN_NO_EV",
        "selected_indices": ",".join(str(int(i)) for i in idx),
        "stakes_frac": ",".join(f"{float(s):.6f}" for s in stakes),
        "total_stake_frac": round(float(stakes.sum()), 6) if len(stakes) > 0 else 0.0,
        "top_pred_value": round(float(p_ens.max()), 6),
    }
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False, indent=2))


def cmd_arena_seed(args: argparse.Namespace) -> None:
    from src.arena.engine import seed_historical_arena

    root = Path(args.root).resolve()
    res = seed_historical_arena(
        root,
        n_days=int(args.days),
        initial_cb=float(args.initial_cb),
        use_llm_commentary=bool(args.llm_commentary),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_arena_commit(args: argparse.Namespace) -> None:
    from src.arena.engine import commit_next_draw

    root = Path(args.root).resolve()
    res = commit_next_draw(root, for_date=args.for_date, fetch_external=not args.no_external)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_arena_settle(args: argparse.Namespace) -> None:
    from src.arena.engine import settle_draw

    root = Path(args.root).resolve()
    res = settle_draw(root, draw_date=args.date)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_arena_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("src.api.app:app", host=args.host, port=int(args.port), reload=bool(args.reload))


def cmd_youtube_crawl(args: argparse.Namespace) -> None:
    import subprocess

    root = Path(args.root).resolve()
    script = root / "scripts" / "youtube" / "crawl_and_clean_7channels.py"
    if args.self_test:
        subprocess.run([sys.executable, str(script), "--self-test"], check=False)
        return
    cmd = [
        sys.executable,
        str(script),
        "--months",
        str(int(args.months)),
        "--max-videos",
        str(int(args.max_videos)),
        "--delay-min",
        str(float(args.delay_min)),
        "--delay-max",
        str(float(args.delay_max)),
    ]
    if args.channels:
        cmd.extend(["--channels", str(args.channels)])
    if args.prefer_ytdlp:
        cmd.append("--prefer-ytdlp")
    if args.cookies:
        cmd.extend(["--cookies", str(args.cookies)])
    if args.cookies_from_browser:
        cmd.extend(["--cookies-from-browser", str(args.cookies_from_browser)])
    subprocess.run(cmd, check=False)


def cmd_arena_auto_commit(args: argparse.Namespace) -> None:
    from src.arena.automation import run_auto_commit

    root = Path(args.root).resolve()
    res = run_auto_commit(
        root,
        for_date=args.for_date,
        fetch_external=not args.no_external,
        force=bool(args.force),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_arena_auto_settle(args: argparse.Namespace) -> None:
    from src.arena.automation import run_auto_settle

    root = Path(args.root).resolve()
    res = run_auto_settle(
        root,
        draw_date=args.date,
        fetch_results=not args.no_fetch,
        max_retries=int(args.retries),
        retry_wait_sec=float(args.retry_wait),
        auto_commit_next=not args.no_commit_next,
        fetch_external_next=not args.no_external,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_arena_auto_daemon(args: argparse.Namespace) -> None:
    from src.arena.automation import run_zero_touch_daemon

    root = Path(args.root).resolve()
    run_zero_touch_daemon(
        root,
        commit_hhmm=str(args.commit_time),
        settle_hhmm=str(args.settle_time),
        poll_seconds=int(args.poll_seconds),
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="XSMB Multi-Expert Pipeline CLI")
    parser.add_argument("--root", default=".", help="Project root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p0 = sub.add_parser("pha0", help="Fetch multi-source data, ingest, and run QA")
    p0.add_argument("--sources", default="github,ketqua,minhngoc,rongbachkim")
    p0.add_argument("--mn-start-year", type=int, default=2005)
    p0.add_argument("--mn-end-year", type=int, default=2026)
    p0.add_argument("--force", action="store_true")
    p0.set_defaults(func=cmd_pha0)

    p1 = sub.add_parser("pha1", help="Run Pha 1 statistical randomness audit (<= 2023-12-31)")
    p1.set_defaults(func=cmd_pha1)

    p3 = sub.add_parser("pha3", help="Run Pha 3 walk-forward validation (2022-2023)")
    p3.add_argument("--target", choices=["loto27", "gdb_last2"], default="loto27")
    p3.add_argument("--history-start", default=None)
    p3.add_argument("--compare-regimes", action="store_true")
    p3.add_argument("--no-calibration", action="store_true")
    p3.add_argument("--candidates", default="", help="Comma-separated candidate experts: e4,e5,e6,e7")
    p3.add_argument("--meta-mode", choices=["hedge", "eg"], default=None)
    p3.set_defaults(func=cmd_pha3)

    p4 = sub.add_parser("pha4", help="Run Pha 4 NULL + Persistent/Station/Drift Audit")
    p4.add_argument("--null-runs", type=int, default=5)
    p4.add_argument("--n-days", type=int, default=1200)
    p4.add_argument("--candidates", default="", help="Comma-separated candidate experts: e4,e5,e6,e7")
    p4.add_argument("--meta-mode", choices=["hedge", "eg"], default=None)
    p4.set_defaults(func=cmd_pha4)

    p5 = sub.add_parser("pha5", help="Run Pha 5 Lockbox evaluation (2024 and 2025-2026)")
    p5.add_argument("--target", choices=["loto27", "gdb_last2"], default="loto27")
    p5.add_argument("--history-start", default=None)
    p5.add_argument("--no-calibration", action="store_true")
    p5.add_argument("--candidates", default="", help="Comma-separated candidate experts: e4,e5,e6,e7")
    p5.add_argument("--meta-mode", choices=["hedge", "eg"], default=None)
    p5.add_argument("--allow-reopen", action="store_true")
    p5.set_defaults(func=cmd_pha5)

    pu = sub.add_parser("update-daily", help="Incrementally fetch latest draws (ketqua + minhngoc) and re-validate")
    pu.set_defaults(func=cmd_update_daily)

    pn = sub.add_parser("predict-next", help="Generate strictly causal next-draw probability ranking & Selective verdict")
    pn.add_argument("--target", choices=["loto27", "gdb_last2"], default="loto27")
    pn.add_argument("--for-date", default=None, help="YYYY-MM-DD (defaults to last_draw + 1 day)")
    pn.add_argument("--history-start", default=None)
    pn.add_argument("--candidates", default="e6,e7")
    pn.add_argument("--meta-mode", choices=["hedge", "eg"], default=None)
    pn.set_defaults(func=cmd_predict_next)

    pse = sub.add_parser("scan-extended", help="Run A2 extended BH-FDR scans (3 càng, Xiên 2, 107x107 bridges, Tổng/Chạm/Bóng)")
    pse.add_argument("--max-date", default="2023-12-31")
    pse.set_defaults(func=cmd_scan_extended)

    pcv = sub.add_parser("cv-targets", help="Run A3 expanding CV (2018-2023) on any supported target")
    pcv.add_argument("--target", choices=["loto27", "gdb_last2", "de2", "lo2_nhay", "de3", "lo3_nhay", "xien2"], default="lo2_nhay")
    pcv.add_argument("--history-start", default="2005-01-01")
    pcv.add_argument("--candidates", default="")
    pcv.add_argument("--no-gbdt", action="store_true")
    pcv.set_defaults(func=cmd_cv_targets)

    pev = sub.add_parser("ev-backtest", help="Run A4 CV EV/Kelly backtest and freeze strategies strictly <= 2023-12-31")
    pev.add_argument("--table", choices=["traditional", "near_fair", "all"], default="all")
    pev.add_argument("--history-start", default="2005-01-01")
    pev.add_argument("--no-gbdt", action="store_true")
    pev.set_defaults(func=cmd_ev_backtest)

    pg = sub.add_parser("gate", help="Run A5 one-shot Hard Go/No-Go Gate on 2024 and 2025-2026")
    pg.set_defaults(func=cmd_gate)

    ppt = sub.add_parser("paper-trade", help="Log strictly causal paper-trading decision (zero real money) before draw time")
    ppt.add_argument("--target", choices=["lo2_nhay", "de2", "de3", "xien2"], default="lo2_nhay")
    ppt.add_argument("--table", choices=["traditional", "near_fair"], default="near_fair")
    ppt.add_argument("--for-date", default=None)
    ppt.add_argument("--no-gbdt", action="store_true")
    ppt.set_defaults(func=cmd_paper_trade)

    pas = sub.add_parser("arena-seed", help="Seed SQLite arena.db via strictly causal historical replay")
    pas.add_argument("--days", type=int, default=365)
    pas.add_argument("--initial-cb", type=float, default=10_000_000.0)
    pas.add_argument("--llm-commentary", action="store_true")
    pas.set_defaults(func=cmd_arena_seed)

    pac = sub.add_parser("arena-commit", help="Generate & SHA-256 lock all 18 Arena Bots' allocations (incl. 7 YouTube Hybrid RAG) before 18:30")
    pac.add_argument("--for-date", default=None)
    pac.add_argument("--no-external", action="store_true")
    pac.set_defaults(func=cmd_arena_commit)

    past = sub.add_parser("arena-settle", help="Verify SHA-256 commitment and settle cb PnL after 18:35 draw")
    past.add_argument("--date", required=True)
    past.set_defaults(func=cmd_arena_settle)

    pasv = sub.add_parser("arena-serve", help="Start FastAPI Arena backend server")
    pasv.add_argument("--host", default="127.0.0.1")
    pasv.add_argument("--port", type=int, default=8000)
    pasv.add_argument("--reload", action="store_true")
    pasv.set_defaults(func=cmd_arena_serve)

    pyc = sub.add_parser("youtube-crawl", help="Pipeline v3: Crawl & clean Vietnamese transcripts from the 7 YouTube XSMB persona channels")
    pyc.add_argument("--months", type=int, default=3)
    pyc.add_argument("--max-videos", type=int, default=120)
    pyc.add_argument("--delay-min", type=float, default=2.0)
    pyc.add_argument("--delay-max", type=float, default=5.0)
    pyc.add_argument("--channels", default="all", help="Comma-separated channel_keys or 'all'")
    pyc.add_argument("--prefer-ytdlp", action="store_true")
    pyc.add_argument("--cookies", default=None)
    pyc.add_argument("--cookies-from-browser", default=None)
    pyc.add_argument("--self-test", action="store_true")
    pyc.set_defaults(func=cmd_youtube_crawl)

    paac = sub.add_parser("arena-auto-commit", help="Zero-Touch 17:00 idempotent auto-commit with pipeline audit log")
    paac.add_argument("--for-date", default=None)
    paac.add_argument("--no-external", action="store_true")
    paac.add_argument("--force", action="store_true")
    paac.set_defaults(func=cmd_arena_auto_commit)

    paas = sub.add_parser("arena-auto-settle", help="Zero-Touch 18:35 auto-update XSMB + exact v3 settle + next commit")
    paas.add_argument("--date", default=None)
    paas.add_argument("--no-fetch", action="store_true")
    paas.add_argument("--retries", type=int, default=3)
    paas.add_argument("--retry-wait", type=float, default=20.0)
    paas.add_argument("--no-commit-next", action="store_true")
    paas.add_argument("--no-external", action="store_true")
    paas.set_defaults(func=cmd_arena_auto_settle)

    paad = sub.add_parser("arena-auto-daemon", help="Run built-in UTC+7 Zero-Touch daily scheduler daemon (17:00 commit / 18:35 settle)")
    paad.add_argument("--commit-time", default="17:00")
    paad.add_argument("--settle-time", default="18:35")
    paad.add_argument("--poll-seconds", type=int, default=30)
    paad.set_defaults(func=cmd_arena_auto_daemon)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
