from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import pandas as pd

from config import ANGEL_ONE_INTRADAY, HarnessConfig, ZERODHA_INTRADAY
from data_loader import load_nifty_1m_cache
from strategy_orb import FilteredORBStrategy
from validator import run_three_way_validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run audited 3-way validation for Filtered 15m ORB + TOD-RVOL.")
    parser.add_argument("--cache-dir", required=True, help="Directory with per-symbol 1m .parquet/.csv files")
    parser.add_argument("--out-dir", default="validation_out", help="Directory for CSV audit reports")
    parser.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    parser.add_argument("--capital", type=float, default=200_000.0)
    parser.add_argument("--risk", type=float, default=2_000.0)
    parser.add_argument("--reserve-margin-on-arm", action="store_true", help="Resting exchange SL-M margin mode")
    args = parser.parse_args()

    cfg = HarnessConfig(
        capital=args.capital,
        risk_per_trade=args.risk,
        broker=ANGEL_ONE_INTRADAY if args.broker == "angel" else ZERODHA_INTRADAY,
        reserve_margin_on_arm=args.reserve_margin_on_arm,
    )

    print(f"Loading 1m cache from {args.cache_dir} ...")
    market_days = load_nifty_1m_cache(args.cache_dir, cfg)
    if not market_days:
        print("ERROR: Zero valid trading days remained after liquidity/completeness/warmup filters.", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(market_days)} valid trading days ({market_days[0].day} -> {market_days[-1].day}).")

    strategy = FilteredORBStrategy()
    report = run_three_way_validation(strategy, market_days, cfg)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report["is_grid"].to_csv(out_path / "orb_is_grid.csv", index=False)

    print(f"\n=== FINAL VERDICT: {report['status']} ===")
    winner = report["winner"]
    if winner is None:
        print("No arm/cell cleared IS sample floor, profitability, and plateau stability.")
        print(f"Full IS grid saved to: {out_path / 'orb_is_grid.csv'}")
        return

    print(f"Locked Config: Arm={winner.arm.name} ({winner.arm.description}) | Side={winner.side_mode} | Params={winner.params}")
    splits = [("IS ", winner.is_metrics), ("Val", winner.val_metrics)]
    if winner.oos_metrics is not None:
        splits.append(("OOS", winner.oos_metrics))

    for split_name, m in splits:
        print(
            f"  [{split_name}] N={m.n_trades:4d} | WR={m.win_rate*100:5.1f}% | NetPF={m.net_pf:5.2f} | "
            f"ExpR={m.expectancy_r:+.3f}R | NetPnL=₹{m.total_net_pnl:,.0f} | MaxDD=₹{m.max_dd_inr:,.0f} | "
            f"TopDayRemovedPF={m.top_day_removed_pf:5.2f}"
        )

    slip_line = f"  [1.5x Slip] IS PF={winner.slip15_is_pf:.2f} | Val PF={winner.slip15_val_pf:.2f}"
    if winner.slip15_oos_pf is not None:
        slip_line += f" | OOS PF={winner.slip15_oos_pf:.2f}"
    print(slip_line)

    for label, nulls in [("IS", winner.null_is), ("Val+OOS", winner.null_val_oos)]:
        for n in nulls:
            print(
                f"  [Null {label}] {n.null_name}: obsPF={n.observed_pf:.2f} vs p95={n.p95_null_pf:.2f} "
                f"(p={n.p_value:.4f}) -> {'PASS' if n.passed else 'FAIL'}"
            )

    print("\nGate Checklist:")
    for gate, ok in winner.gates_passed.items():
        print(f"  {gate}: {'PASS' if ok else 'FAIL'}")

    if winner.oos_trades:
        pd.DataFrame([asdict(t) for t in winner.oos_trades]).to_csv(out_path / "orb_oos_trades.csv", index=False)
    print(f"\nReports written to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
