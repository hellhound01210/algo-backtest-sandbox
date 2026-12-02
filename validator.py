from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
import math
from typing import Any

import numpy as np
import pandas as pd

from config import HarnessConfig, SLIPPAGE_1_5X
from data_loader import MarketDay
from engine_1m import run_backtest
from strategy_base import ArmSpec, NullResult, StrategyPlugin, TradeRecord


@dataclass
class PerfMetrics:
    n_trades: int
    win_rate: float
    net_pf: float
    expectancy_r: float
    total_net_pnl: float
    max_dd_inr: float
    calmar: float
    top_day_removed_pf: float


def compute_metrics(trades: list[TradeRecord], n_trading_days: int) -> PerfMetrics:
    if not trades:
        return PerfMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    pnls = np.array([t.net_pnl for t in trades], dtype=float)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = -pnls[pnls < 0]
    gp = float(wins.sum())
    gl = float(losses.sum())
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)

    by_day: dict[Any, float] = {}
    for t in trades:
        by_day[t.day] = by_day.get(t.day, 0.0) + t.net_pnl
    daily_vals = np.array([by_day[d] for d in sorted(by_day)], dtype=float)
    eq = np.cumsum(daily_vals)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = peak - eq
    max_dd = float(dd.max()) if len(dd) else 0.0
    ann_factor = 252.0 / max(1, n_trading_days)
    ann_pnl = float(pnls.sum()) * ann_factor
    calmar = (ann_pnl / max_dd) if max_dd > 0 else (float("inf") if ann_pnl > 0 else 0.0)

    if len(by_day) > 1:
        best_day = max(by_day, key=by_day.get)
        rem_pnls = np.array([t.net_pnl for t in trades if t.day != best_day], dtype=float)
        r_gp = float(rem_pnls[rem_pnls > 0].sum())
        r_gl = float(-rem_pnls[rem_pnls < 0].sum())
        top_day_pf = (r_gp / r_gl) if r_gl > 0 else (float("inf") if r_gp > 0 else 0.0)
    else:
        top_day_pf = 0.0

    return PerfMetrics(
        n_trades=len(trades),
        win_rate=float((pnls > 0).mean()),
        net_pf=pf,
        expectancy_r=float(rs.mean()),
        total_net_pnl=float(pnls.sum()),
        max_dd_inr=max_dd,
        calmar=calmar,
        top_day_removed_pf=top_day_pf,
    )


def split_chronological(
    market_days: list[MarketDay],
    cfg: HarnessConfig,
) -> tuple[list[MarketDay], list[MarketDay], list[MarketDay]]:
    n = len(market_days)
    i_is = int(n * cfg.is_frac)
    i_val = i_is + int(n * cfg.val_frac)
    return market_days[:i_is], market_days[i_is:i_val], market_days[i_val:]


def _nd_plateau_check(
    grid_values: list[list[Any]],
    pf_map: dict[tuple[int, ...], float],
    selected_idx: tuple[int, ...],
) -> tuple[bool, float, float]:
    """
    N-dimensional Manhattan-distance-1 plateau gate on finite excess PF (PF - 1).
    Requires >= 2/3 of grid cells with PF >= 1.10 and selected (PF - 1) <= 1.5 * median(neighbor (PF - 1)).
    """
    sel_pf = pf_map[selected_idx]
    if not math.isfinite(sel_pf):
        return False, 0.0, -1.0

    total_cells = len(pf_map)
    passing_cells = sum(1 for pf in pf_map.values() if math.isfinite(pf) and pf >= 1.10)
    frac_pass = passing_cells / max(1, total_cells)

    neighbors = []
    dims = [len(v) for v in grid_values]
    for dim_i, dim_len in enumerate(dims):
        for step in (-1, 1):
            nxt = selected_idx[dim_i] + step
            if 0 <= nxt < dim_len:
                n_idx = list(selected_idx)
                n_idx[dim_i] = nxt
                n_pf = pf_map[tuple(n_idx)]
                if math.isfinite(n_pf):
                    neighbors.append(n_pf)

    sel_excess = sel_pf - 1.0
    med_neighbor_excess = float(np.median([p - 1.0 for p in neighbors])) if neighbors else -1.0

    passed = (
        frac_pass >= (2.0 / 3.0 - 1e-9)
        and sel_excess > 0.0
        and med_neighbor_excess > 0.0
        and sel_excess <= 1.5 * med_neighbor_excess
    )
    return passed, frac_pass, med_neighbor_excess


def _determine_is_side_mode(trades_both: list[TradeRecord], n_days: int) -> str:
    """Locks Long+Short vs. single-side strictly inside IS if one side is persistently net-negative."""
    m_long = compute_metrics([t for t in trades_both if t.side == "LONG"], n_days)
    m_short = compute_metrics([t for t in trades_both if t.side == "SHORT"], n_days)
    if m_long.n_trades >= 40 and m_short.n_trades >= 40:
        if m_long.net_pf >= 1.15 and m_short.net_pf < 0.95:
            return "LONG_ONLY"
        if m_short.net_pf >= 1.15 and m_long.net_pf < 0.95:
            return "SHORT_ONLY"
    return "BOTH"


@dataclass
class CandidateEvaluation:
    arm: ArmSpec
    params: dict[str, Any]
    side_mode: str
    is_metrics: PerfMetrics
    val_metrics: PerfMetrics
    oos_metrics: PerfMetrics | None
    plateau_passed: bool
    plateau_frac: float
    slip15_is_pf: float
    slip15_val_pf: float
    slip15_oos_pf: float | None
    null_is: list[NullResult]
    null_val_oos: list[NullResult]
    gates_passed: dict[str, bool]
    oos_trades: list[TradeRecord]


def run_three_way_validation(
    strategy: StrategyPlugin,
    market_days: list[MarketDay],
    cfg: HarnessConfig,
) -> dict[str, Any]:
    """
    Audited 50/25/25 Chronological Holdout Protocol:
      1. IS (50%): grid search, side restriction, plateau check, select <= 1 finalist per complexity_tier.
      2. Val (25%): untouched confirmation + generic complexity_tier Parsimony -> lock 1 config.
                    HALTS with REJECT_VAL before touching OOS if any IS/Val gate fails.
      3. OOS (25%): single-shot final verdict on the locked configuration + matched 1,000-draw nulls.
    """
    is_days, val_days, oos_days = split_chronological(market_days, cfg)
    grid_dict = strategy.param_grid()
    grid_keys = list(grid_dict.keys())
    grid_vals = [grid_dict[k] for k in grid_keys]
    idx_tuples = list(product(*[range(len(v)) for v in grid_vals]))

    rng = np.random.default_rng(cfg.random_seed)
    cfg_15x = replace(cfg, slippage=SLIPPAGE_1_5X)

    # --- Phase 1: In-Sample (IS) Selection Only ---
    is_table_rows = []
    finalists_by_tier: dict[int, tuple[ArmSpec, dict[str, Any], str, PerfMetrics, float, bool, float]] = {}

    for arm in strategy.arms():
        mid_idx = tuple(len(v) // 2 for v in grid_vals)
        mid_params = {k: grid_vals[i][mid_idx[i]] for i, k in enumerate(grid_keys)}
        probe_trades = run_backtest(strategy, is_days, arm, mid_params, cfg, side_mode="BOTH")
        side_mode = _determine_is_side_mode(probe_trades, len(is_days))

        pf_map: dict[tuple[int, ...], float] = {}
        metrics_map: dict[tuple[int, ...], PerfMetrics] = {}

        for idx in idx_tuples:
            params = {k: grid_vals[i][idx[i]] for i, k in enumerate(grid_keys)}
            tr = run_backtest(strategy, is_days, arm, params, cfg, side_mode=side_mode)
            m = compute_metrics(tr, len(is_days))
            pf_map[idx] = m.net_pf
            metrics_map[idx] = m
            is_table_rows.append(
                {
                    "arm": arm.name,
                    "tier": arm.complexity_tier,
                    "stop_mode": arm.stop_mode,
                    "side_mode": side_mode,
                    **params,
                    "is_trades": m.n_trades,
                    "is_wr": round(m.win_rate, 4),
                    "is_pf": round(m.net_pf, 4),
                    "is_exp_r": round(m.expectancy_r, 4),
                    "is_calmar": round(m.calmar, 3),
                }
            )

        best_idx = None
        best_score = -1.0
        best_plateau = (False, 0.0, -1.0)
        for idx in idx_tuples:
            m = metrics_map[idx]
            p_ok, p_frac, p_med = _nd_plateau_check(grid_vals, pf_map, idx)
            if m.n_trades >= cfg.min_trades_is and m.net_pf >= 1.25 and m.expectancy_r >= 0.08 and p_ok:
                score = p_med + (m.net_pf - 1.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
                    best_plateau = (p_ok, p_frac, p_med)

        if best_idx is not None:
            chosen_params = {k: grid_vals[i][best_idx[i]] for i, k in enumerate(grid_keys)}
            cand = (arm, chosen_params, side_mode, metrics_map[best_idx], best_score, best_plateau[0], best_plateau[1])
            prev = finalists_by_tier.get(arm.complexity_tier)
            if prev is None or cand[4] > prev[4]:
                finalists_by_tier[arm.complexity_tier] = cand

    is_grid_df = pd.DataFrame(is_table_rows)

    if not finalists_by_tier:
        return {
            "status": "NO_VIABLE_CANDIDATE_IN_IS",
            "is_grid": is_grid_df,
            "winner": None,
        }

    # --- Phase 2: Validation (Val) Confirmation + Generic Complexity-Tier Parsimony ---
    val_evals: dict[int, tuple[ArmSpec, dict[str, Any], str, PerfMetrics, PerfMetrics, list[TradeRecord], bool, float, float, float]] = {}
    for tier in sorted(finalists_by_tier.keys()):
        arm, params, side_mode, is_m, _, p_ok, p_frac = finalists_by_tier[tier]
        val_trades = run_backtest(strategy, val_days, arm, params, cfg, side_mode=side_mode)
        val_m = compute_metrics(val_trades, len(val_days))
        slip15_is_m = compute_metrics(run_backtest(strategy, is_days, arm, params, cfg_15x, side_mode=side_mode), len(is_days))
        slip15_val_m = compute_metrics(run_backtest(strategy, val_days, arm, params, cfg_15x, side_mode=side_mode), len(val_days))
        val_evals[tier] = (
            arm, params, side_mode, is_m, val_m, val_trades, p_ok, p_frac, slip15_is_m.net_pf, slip15_val_m.net_pf
        )

    def _calmar_beats(cand_c: float, base_c: float) -> bool:
        return math.isfinite(cand_c) and math.isfinite(base_c) and base_c > 0.0 and cand_c >= 1.15 * base_c

    tiers_sorted = sorted(val_evals.keys())
    locked = val_evals[tiers_sorted[0]]
    for higher_tier in tiers_sorted[1:]:
        cand = val_evals[higher_tier]
        if cand[4].n_trades < cfg.min_trades_val or not math.isfinite(cand[4].net_pf):
            continue
        beats_is = (cand[3].net_pf - locked[3].net_pf >= 0.08) or _calmar_beats(cand[3].calmar, locked[3].calmar)
        beats_val = (cand[4].net_pf - locked[4].net_pf >= 0.08) or _calmar_beats(cand[4].calmar, locked[4].calmar)
        if beats_is and beats_val:
            locked = cand

    arm, params, side_mode, is_m, val_m, val_trades, p_ok, p_frac, s15_is, s15_val = locked

    # Run IS nulls BEFORE touching OOS so failed candidates never contaminate OOS
    is_trades = run_backtest(strategy, is_days, arm, params, cfg, side_mode=side_mode)
    null_is = strategy.run_matched_nulls(is_trades, is_days, arm, params, cfg, side_mode, cfg.mc_draws, rng)

    pre_oos_gates = {
        "G1_SampleFloor_IS_Val": (is_m.n_trades >= cfg.min_trades_is and val_m.n_trades >= cfg.min_trades_val),
        "G2_Profitability_IS_Val": (
            is_m.net_pf >= 1.25 and is_m.expectancy_r >= 0.08
            and val_m.net_pf >= 1.20 and val_m.expectancy_r >= 0.06
        ),
        "G3_PlateauStability": p_ok,
        "G4_Slippage1_5x_IS_Val": (s15_is > 1.05 and s15_val > 1.05),
        "G5_TopDayTail_Val": (val_m.top_day_removed_pf > 1.00),
        "G6_MatchedNulls_IS": all(n.passed for n in null_is),
    }

    if not all(pre_oos_gates.values()):
        winner = CandidateEvaluation(
            arm=arm,
            params=params,
            side_mode=side_mode,
            is_metrics=is_m,
            val_metrics=val_m,
            oos_metrics=None,
            plateau_passed=p_ok,
            plateau_frac=p_frac,
            slip15_is_pf=s15_is,
            slip15_val_pf=s15_val,
            slip15_oos_pf=None,
            null_is=null_is,
            null_val_oos=[],
            gates_passed=pre_oos_gates,
            oos_trades=[],
        )
        return {
            "status": "REJECT_VAL (OOS_UNTOUCHED)",
            "is_grid": is_grid_df,
            "winner": winner,
        }

    # --- Phase 3: Single-Shot Holdout (OOS) Verdict ---
    oos_trades = run_backtest(strategy, oos_days, arm, params, cfg, side_mode=side_mode)
    oos_m = compute_metrics(oos_trades, len(oos_days))
    slip15_oos_m = compute_metrics(run_backtest(strategy, oos_days, arm, params, cfg_15x, side_mode=side_mode), len(oos_days))
    null_val_oos = strategy.run_matched_nulls(
        val_trades + oos_trades, val_days + oos_days, arm, params, cfg, side_mode, cfg.mc_draws, rng
    )

    gates = {
        "G1_SampleFloor": (
            is_m.n_trades >= cfg.min_trades_is
            and val_m.n_trades >= cfg.min_trades_val
            and oos_m.n_trades >= cfg.min_trades_oos
        ),
        "G2_AlignedProfitability": (
            is_m.net_pf >= 1.25 and is_m.expectancy_r >= 0.08
            and val_m.net_pf >= 1.20 and val_m.expectancy_r >= 0.06
            and oos_m.net_pf >= 1.15 and oos_m.expectancy_r >= 0.05
        ),
        "G3_PlateauStability": p_ok,
        "G4_Slippage1_5x": (s15_is > 1.05 and s15_val > 1.05),
        "G5_TopDayTailCheck": (val_m.top_day_removed_pf > 1.00 and oos_m.top_day_removed_pf > 1.00),
        "G6_MatchedNulls": all(n.passed for n in null_is) and all(n.passed for n in null_val_oos),
    }

    winner = CandidateEvaluation(
        arm=arm,
        params=params,
        side_mode=side_mode,
        is_metrics=is_m,
        val_metrics=val_m,
        oos_metrics=oos_m,
        plateau_passed=p_ok,
        plateau_frac=p_frac,
        slip15_is_pf=s15_is,
        slip15_val_pf=s15_val,
        slip15_oos_pf=slip15_oos_m.net_pf,
        null_is=null_is,
        null_val_oos=null_val_oos,
        gates_passed=gates,
        oos_trades=oos_trades,
    )

    return {
        "status": "PROMOTE_TO_PAPER" if all(gates.values()) else "REJECT_OOS",
        "is_grid": is_grid_df,
        "winner": winner,
    }
