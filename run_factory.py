import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import numpy as np
import polars as pl
import yaml

from audit.kill_gates import evaluate_gates, profit_factor
from data.features import build_causal_features
from data.loader import load_parquet_bundle
from engine.cost_model import MISCostConfig
from engine.simulator import simulate_signals
from notify.telegram_alert import send_telegram_alert

STATE_DIR = Path("state")
REPORT_DIR = STATE_DIR / "reports"
LEDGER_PATH = STATE_DIR / "trial_ledger.json"


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _update_trial_ledger(family: str, mode: str, added_trials: int) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    else:
        ledger = {"total_discovery_trials": 0, "total_vault_trials": 0, "history": []}

    key = "total_vault_trials" if mode == "vault" else "total_discovery_trials"
    ledger[key] = int(ledger.get(key, 0)) + added_trials
    ledger["history"].append(
        {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "family": family,
            "mode": mode,
            "trials": added_trials,
        }
    )
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger[key]


def _split_discovery_and_vault(
    df: pl.DataFrame, vault_months: int
) -> tuple[pl.DataFrame, pl.DataFrame, list]:
    all_dates = sorted(df["date"].unique().to_list())
    vault_days = int(round(vault_months * 21))
    if len(all_dates) <= vault_days + 100:
        raise ValueError("Not enough trading days for discovery + 18m vault split.")

    disc_dates = all_dates[:-vault_days]
    vault_dates = all_dates[-vault_days:]
    disc_df = df.filter(pl.col("date").is_in(disc_dates))
    vault_df = df.filter(pl.col("date").is_in(vault_dates))
    return disc_df, vault_df, disc_dates


def _compute_fold_pfs(
    trades_by_date: dict,
    disc_dates: list,
    n_folds: int,
    embargo_days: int,
) -> list[float]:
    chunks = np.array_split(np.array(disc_dates, dtype=object), n_folds)
    fold_pfs: list[float] = []
    for chunk in chunks:
        if len(chunk) <= 2 * embargo_days:
            fold_pfs.append(0.0)
            continue
        valid_dates = set(chunk[embargo_days:-embargo_days].tolist())
        pnls = [
            p for dt, plist in trades_by_date.items() if dt in valid_dates for p in plist
        ]
        fold_pfs.append(profit_factor(np.array(pnls, dtype=float)) if pnls else 0.0)
    return fold_pfs


def _neighbor_pass_ratio(
    best_params: dict, all_results: list[dict], min_fold_pf: float
) -> float:
    keys = [k for k, v in best_params.items() if isinstance(v, (int, float))]
    neighbors = []
    for r in all_results:
        p = r["params"]
        if p == best_params:
            continue
        diffs = 0
        within = True
        for k in keys:
            bv, pv = best_params[k], p[k]
            if pv != bv:
                diffs += 1
                if bv != 0 and abs(pv - bv) / abs(bv) > 0.35:
                    within = False
        if diffs == 1 and within:
            neighbors.append(r["pf_base"])

    if not neighbors:
        return 0.0
    return sum(1 for pf in neighbors if pf > min_fold_pf) / len(neighbors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--mode", choices=["discover", "vault"], default="discover")
    args = parser.parse_args()

    cfg = _load_yaml("config/factory_config.yml")
    gates = _load_yaml("config/kill_gates.yml")["gates"]
    cost_cfg = MISCostConfig(**cfg["mis_costs"])

    data_repo = os.getenv("DATA_REPO", "hellhound01210/algo-paper-trader")
    raw_df = load_parquet_bundle(
        repo=data_repo,
        tag=cfg["data"]["primary_release_tag"],
        asset_name=cfg["data"]["primary_asset"],
    )

    feat_df = build_causal_features(
        raw_df,
        benchmark_symbol=cfg["data"]["benchmark_symbol"],
        min_bars_per_day=cfg["data"]["min_bars_per_day"],
        min_turnover_inr=cfg["data"]["min_20d_median_turnover_inr"],
    )

    disc_df, vault_df, disc_dates = _split_discovery_and_vault(
        feat_df, vault_months=cfg["splits"]["vault_months"]
    )
    target_df = disc_df if args.mode == "discover" else vault_df
    trading_days = len(target_df["date"].unique())

    fam = importlib.import_module(f"families.{args.family}")
    total_trials = _update_trial_ledger(
        family=args.family,
        mode=args.mode,
        added_trials=len(fam.PARAM_GRID),
    )

    capital = float(cfg["execution"]["capital_inr"])
    max_slots = int(cfg["execution"]["max_concurrent_slots"])

    all_results: list[dict] = []
    for params in fam.PARAM_GRID:
        sig_df = fam.generate_signals(target_df, params)
        trades = simulate_signals(
            sig_df,
            capital_inr=capital,
            max_slots=max_slots,
            last_entry_tod=cfg["execution"]["last_entry_ist"],
            squareoff_tod=cfg["execution"]["hard_squareoff_ist"],
            cost_cfg=cost_cfg,
        )

        pnl_base = np.array([t.net_pnl_base for t in trades], dtype=float)
        pnl_stress = np.array([t.net_pnl_stress for t in trades], dtype=float)

        by_date: dict = {}
        for t in trades:
            by_date.setdefault(t.date, []).append(t.net_pnl_base)

        active_dates = sorted(target_df["date"].unique().to_list())
        daily_ret = np.array(
            [sum(by_date.get(d, [])) / capital for d in active_dates], dtype=float
        )
        fold_pfs = (
            _compute_fold_pfs(
                by_date,
                disc_dates,
                cfg["splits"]["cv_folds"],
                cfg["splits"]["embargo_trading_days"],
            )
            if args.mode == "discover"
            else [profit_factor(pnl_base)]
        )

        all_results.append(
            {
                "params": params,
                "pf_base": profit_factor(pnl_base) if len(pnl_base) else 0.0,
                "pnl_base": pnl_base,
                "pnl_stress": pnl_stress,
                "fold_pfs": fold_pfs,
                "daily_ret": daily_ret,
            }
        )

    best = max(all_results, key=lambda r: r["pf_base"])
    plateau = (
        _neighbor_pass_ratio(best["params"], all_results, gates["min_fold_pf"])
        if args.mode == "discover"
        else 1.0
    )

    audit = evaluate_gates(
        trades_base=best["pnl_base"],
        trades_stress=best["pnl_stress"],
        fold_pfs=best["fold_pfs"],
        daily_returns=best["daily_ret"],
        total_trials=total_trials,
        trading_days=trading_days,
        neighbor_pass_ratio=plateau,
        gates=gates,
    )

    report = {
        "family": args.family,
        "mode": args.mode,
        "total_trials_penalized": total_trials,
        "best_params": best["params"],
        "audit": audit,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = REPORT_DIR / f"{args.family}_{args.mode}_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if audit["passed_discovery_gates"] else "FAIL"
    m = audit["metrics"]
    msg = (
        f"[Intraday Factory] {args.family} ({args.mode}) -> {status}\n"
        f"Best: {best['params']}\n"
        f"PF Base: {m['pf_base']} | Stress: {m['pf_stress']} | DSR: {m['dsr']}\n"
        f"Folds: {m['positive_folds']}/5 | Trades/yr: {m['trades_per_year']} | Plateau: {m['neighbor_pass_ratio']}"
    )
    print(msg)
    send_telegram_alert(msg)


if __name__ == "__main__":
    main()
