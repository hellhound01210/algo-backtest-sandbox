"""
stress_test_etf_top1.py
Offline Robustness & Core-Satellite Stress Tester for NSE Tactical ETF Rotation.

Runs strictly on clean Day T+1 CLOSE fills (immune to 9:15 AM NSE freak opens) using the
cached ETF CSVs and 2026 fee/tax engine from validate_etf_rotation.py.

Suites:
  1. Timing & Frequency Robustness (Mon-Fri weekly, Biweekly Even/Odd, Monthly)
  2. Lookback, Rank-Buffer, Filter & 2x-Slippage Plateau
  3. Core-Satellite Blends (Shared-Demat FIFO vs Separate-Demat / Distinct-Ticker FIFO)
  4. Calendar-Year Returns (2021-2026) & Apples-to-Apples Ex-Best-Episode Audit
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from validate_etf_rotation import (
    ALL_ETFS,
    DEFENSIVE_ETF,
    RISK_ETFS,
    AnnualTaxLedger,
    TaxLot,
    build_single_etf_benchmark,
    calc_cagr,
    calc_etf_buy_charges,
    calc_etf_sell_charges,
    equity_metrics,
    fiscal_year_key,
    load_or_fetch_etf_universe,
    prepare_etf_panels,
)


# =============================================================================
# 1. CONFIGURATION & CAUSAL SIGNAL HELPERS
# =============================================================================

@dataclass(frozen=True)
class StressConfig:
    name: str
    core_weight: float = 0.0           # 0.0 = Pure Top-1, 0.5 = 50/50 Blend, 1.0 = Pure EW_4ETF
    separate_sleeves: bool = False     # True = Separate Demat / Distinct ETF tickers (isolated FIFO, shared PAN tax)
    freq: str = "W"                    # "W", "2W", "M"
    weekday: int = 4                   # 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri
    biweekly_phase: int = 0            # 0 = Even ISO weeks, 1 = Odd ISO weeks (for freq="2W")
    lookback: str = "3M+6M"            # "3M", "6M", "9M", "3M+6M", "3M+6M+9M"
    rank_buffer: int = 1               # Keep held tactical ETF if still in top (1 + rank_buffer)
    require_above_200dma: bool = True
    require_beat_cash: bool = True
    slippage_pct: float = 0.0015       # 0.15% per side on Close fills
    starting_capital: float = 100_000.0
    slab_tax_rate: float = 0.20


def build_lookback_panels(close_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Precomputes strictly causal 3M/6M/9M returns and 200-DMA (all warmed by Day 200)."""
    panels: Dict[str, pd.DataFrame] = {}
    for sym in ALL_ETFS:
        c = close_df[sym]
        r63 = c / c.shift(63) - 1.0
        r126 = c / c.shift(126) - 1.0
        r189 = c / c.shift(189) - 1.0
        sma200 = c.rolling(200, min_periods=200).mean()
        panels[sym] = pd.DataFrame(
            {
                "close": c,
                "sma200": sma200,
                "3M": r63,
                "6M": r126,
                "9M": r189,
                "3M+6M": 0.5 * r63 + 0.5 * r126,
                "3M+6M+9M": (r63 + r126 + r189) / 3.0,
            },
            index=close_df.index,
        )
    return panels


def compute_signal_dates(
    eval_dates: List[str],
    freq: str,
    target_wd: int = 4,
    biweekly_phase: int = 0,
) -> set[str]:
    """
    Holiday-safe causal signal schedule.
    Groups ALL eval_dates first so the final partial week behaves identically to live trading,
    then excludes eval_dates[-1] since execution requires Day T+1 inside eval_dates.
    """
    if len(eval_dates) < 2:
        return set()

    last_dt = eval_dates[-1]
    sig_dates: set[str] = set()

    if freq == "M":
        for i in range(len(eval_dates) - 1):
            d_cur = datetime.strptime(eval_dates[i], "%Y-%m-%d").date()
            d_nxt = datetime.strptime(eval_dates[i + 1], "%Y-%m-%d").date()
            if (d_cur.year, d_cur.month) != (d_nxt.year, d_nxt.month):
                sig_dates.add(eval_dates[i])
        return sig_dates

    by_week: Dict[Tuple[int, int], List[str]] = {}
    for dt in eval_dates:
        d = datetime.strptime(dt, "%Y-%m-%d").date()
        by_week.setdefault(d.isocalendar()[:2], []).append(dt)

    sorted_weeks = sorted(by_week.keys())
    for idx, wk in enumerate(sorted_weeks):
        if freq == "2W" and (idx % 2 != biweekly_phase):
            continue
        days = by_week[wk]
        eligible = [dt for dt in days if datetime.strptime(dt, "%Y-%m-%d").date().weekday() <= target_wd]
        chosen = eligible[-1] if eligible else days[0]
        if chosen != last_dt:
            sig_dates.add(chosen)

    return sig_dates


def select_tactical_leader(
    dt: str,
    panels: Dict[str, pd.DataFrame],
    cfg: StressConfig,
    current_tac: Optional[str],
) -> str:
    """Selects single Top-1 ETF (or LIQUIDCASE if none pass) with rank-buffer hysteresis."""
    cash_r126 = float(panels[DEFENSIVE_ETF].loc[dt, "6M"])
    if pd.isna(cash_r126):
        cash_r126 = 0.025

    scored: List[Tuple[str, float]] = []
    for sym in RISK_ETFS:
        row = panels[sym].loc[dt]
        c, s200, r126, score = row["close"], row["sma200"], row["6M"], row[cfg.lookback]
        if pd.isna(c) or pd.isna(s200) or pd.isna(r126) or pd.isna(score):
            continue
        if cfg.require_above_200dma and float(c) <= float(s200):
            continue
        if cfg.require_beat_cash and float(r126) <= cash_r126:
            continue
        scored.append((sym, float(score)))

    if not scored:
        return DEFENSIVE_ETF

    scored.sort(key=lambda x: x[1], reverse=True)
    ranked = [sym for sym, _ in scored]
    keep_cutoff = 1 + cfg.rank_buffer
    if current_tac in ranked[:keep_cutoff]:
        return str(current_tac)
    return ranked[0]


def combined_target_weights(
    core_weight: float,
    tac_sym: Optional[str],
    avail_risk: List[str],
) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    if core_weight > 0.0 and avail_risk:
        per_core = core_weight / len(avail_risk)
        for s in avail_risk:
            weights[s] = weights.get(s, 0.0) + per_core
    tac_w = max(0.0, 1.0 - core_weight)
    if tac_w > 1e-6 and tac_sym:
        weights[tac_sym] = weights.get(tac_sym, 0.0) + tac_w
    return weights


# =============================================================================
# 2. CORE-SATELLITE SIMULATOR (SHARED FIFO OR SEPARATE-DEMAT FIFO + SEBI T+1)
# =============================================================================

def simulate_unified_portfolio(
    close_df: pd.DataFrame,
    panels: Dict[str, pd.DataFrame],
    eval_dates: List[str],
    cfg: StressConfig,
    pay_taxes: bool = True,
) -> Tuple[pd.Series, pd.Series, Dict[str, object]]:
    cash = float(cfg.starting_capital)
    unsettled_cash = 0.0
    min_cash_seen = cash
    unpaid_tax_total = 0.0

    # When separate_sleeves=False, all lots live in tac_lots ("SHARED"); core_lots stays empty.
    # When separate_sleeves=True, Core uses core_lots and Tactical uses tac_lots (both share ONE PAN tax_ledger).
    core_lots: Dict[str, List[TaxLot]] = {s: [] for s in ALL_ETFS}
    tac_lots: Dict[str, List[TaxLot]] = {s: [] for s in ALL_ETFS}
    tax_ledger = AnnualTaxLedger(slab_tax_rate=cfg.slab_tax_rate)

    sig_dates = (
        compute_signal_dates(eval_dates, cfg.freq, cfg.weekday, cfg.biweekly_phase)
        if cfg.core_weight < 1.0
        else set()
    )
    prev_fy = fiscal_year_key(eval_dates[0])

    current_tac: Optional[str] = None
    pending_tac: Optional[str] = None
    sweep_mode: Optional[str] = None  # "FULL" or "TAC"
    order_count = 0
    total_charges = 0.0
    sell_hold_days: List[int] = []

    # Multiplicatively exact episode tracking (recorded at dt Close after switch completes)
    episodes: List[Dict[str, object]] = []
    ep_sym: Optional[str] = None
    ep_start_dt: str = eval_dates[0]
    ep_start_nav: float = float(cfg.starting_capital)
    last_nav: float = float(cfg.starting_capital)

    nav_points: List[Tuple[str, float]] = []
    post_points: List[Tuple[str, float]] = []
    alloc_sums: Dict[str, float] = {s: 0.0 for s in ALL_ETFS}

    def lot_bucket(sleeve: str, sym: str) -> List[TaxLot]:
        if cfg.separate_sleeves and sleeve == "CORE":
            return core_lots[sym]
        return tac_lots[sym]

    def sleeve_qty(sleeve: str, sym: str) -> int:
        return sum(l.qty for l in lot_bucket(sleeve, sym))

    def total_qty(sym: str) -> int:
        if cfg.separate_sleeves:
            return sum(l.qty for l in core_lots[sym]) + sum(l.qty for l in tac_lots[sym])
        return sum(l.qty for l in tac_lots[sym])

    def exec_sell(sleeve: str, sym: str, dt: str, raw_px: float, sell_qty: int) -> None:
        nonlocal cash, unsettled_cash, order_count, total_charges
        if sell_qty <= 0 or pd.isna(raw_px) or raw_px <= 0:
            return
        bucket = lot_bucket(sleeve, sym)
        if not bucket:
            return
        sell_qty = min(sell_qty, sum(l.qty for l in bucket))
        if sell_qty <= 0:
            return

        fill_px = raw_px * (1.0 - cfg.slippage_pct)
        sell_val = fill_px * sell_qty

        rem_chk = sell_qty
        is_overnight = True
        for lot in bucket:
            if rem_chk <= 0:
                break
            if lot.buy_date >= dt:
                is_overnight = False
                break
            rem_chk -= lot.qty

        chg = calc_etf_sell_charges(sym, sell_val, is_overnight=is_overnight)
        total_charges += chg
        order_count += 1

        rem = sell_qty
        w_days = 0
        d_now = datetime.strptime(dt, "%Y-%m-%d").date()
        while rem > 0 and bucket:
            lot = bucket[0]
            take = min(rem, lot.qty)
            proceeds_share = (sell_val - chg) * (take / sell_qty)
            gain = proceeds_share - (lot.unit_cost * take)
            hd = (d_now - datetime.strptime(lot.buy_date, "%Y-%m-%d").date()).days
            tax_ledger.record_realized(sym, gain, hd)
            w_days += hd * take
            lot.qty -= take
            rem -= take
            if lot.qty == 0:
                bucket.pop(0)

        sell_hold_days.append(int(round(w_days / sell_qty)))
        net_proc = sell_val - chg
        if is_overnight:
            hold_20 = round(0.20 * sell_val, 2)
            cash += (net_proc - hold_20)
            unsettled_cash += hold_20
        else:
            cash += net_proc

    def exec_buy(sleeve: str, sym: str, dt: str, raw_px: float, budget: float) -> None:
        nonlocal cash, order_count, total_charges
        if budget <= 150.0 or cash <= 150.0 or pd.isna(raw_px) or raw_px <= 0:
            return
        fill_px = raw_px * (1.0 + cfg.slippage_pct)
        qty = int(min(budget, cash) // fill_px)
        while qty > 0 and (fill_px * qty + calc_etf_buy_charges(sym, fill_px * qty)) > cash:
            qty -= 1
        if qty <= 0:
            return
        buy_val = fill_px * qty
        chg = calc_etf_buy_charges(sym, buy_val)
        total_charges += chg
        order_count += 1
        cash -= (buy_val + chg)
        lot_bucket(sleeve, sym).append(TaxLot(symbol=sym, buy_date=dt, qty=qty, unit_cost=(buy_val + chg) / qty))

    def pay_or_raise_tax(dt: str, tax_due: float, px_map: Dict[str, float]) -> bool:
        nonlocal cash, unpaid_tax_total
        if tax_due <= 0.0:
            return False
        sold_any = False
        if cash < tax_due:
            if cfg.separate_sleeves:
                candidates: List[Tuple[str, str]] = [("TAC", DEFENSIVE_ETF)]
                candidates += [
                    ("TAC", s)
                    for s in sorted(RISK_ETFS, key=lambda x: sleeve_qty("TAC", x) * px_map.get(x, 0.0), reverse=True)
                ]
                candidates += [
                    ("CORE", s)
                    for s in sorted(RISK_ETFS, key=lambda x: sleeve_qty("CORE", x) * px_map.get(x, 0.0), reverse=True)
                ]
            else:
                candidates = [("SHARED", DEFENSIVE_ETF)] + [
                    ("SHARED", s)
                    for s in sorted(RISK_ETFS, key=lambda x: total_qty(x) * px_map.get(x, 0.0), reverse=True)
                ]

            for slv, sym in candidates:
                if cash >= tax_due:
                    break
                px = px_map.get(sym)
                avail_q = sleeve_qty(slv, sym)
                if avail_q <= 0 or not px or px <= 0:
                    continue
                net_unit_t0 = px * (1.0 - cfg.slippage_pct) * 0.795
                need_qty = min(avail_q, int(math.ceil(((tax_due - cash) + 35.0) / max(net_unit_t0, 0.01))))
                if need_qty > 0:
                    exec_sell(slv, sym, dt, px, need_qty)
                    sold_any = True

        paid = min(cash, tax_due)
        cash -= paid
        if tax_due - paid > 0.01:
            unpaid_tax_total += (tax_due - paid)
        return sold_any

    for i, dt in enumerate(eval_dates):
        released_t1 = 0.0
        if unsettled_cash > 0.0:
            released_t1 = unsettled_cash
            cash += unsettled_cash
            unsettled_cash = 0.0

        cur_fy = fiscal_year_key(dt)
        is_new_fy = (cur_fy != prev_fy)
        tax_due = 0.0
        if is_new_fy:
            if pay_taxes:
                tax_due = tax_ledger.settle_fy(fy_label=prev_fy)
            prev_fy = cur_fy

        px_map = {s: float(close_df.loc[dt, s]) for s in ALL_ETFS if pd.notna(close_df.loc[dt, s])}
        avail_risk = [s for s in RISK_ETFS if s in px_map]

        is_first_day = (i == 0)
        if is_first_day and cfg.core_weight < 1.0:
            master_idx = close_df.index.get_loc(dt)
            prior_dt = str(close_df.index[max(0, master_idx - 1)])
            pending_tac = select_tactical_leader(prior_dt, panels, cfg, None)

        tac_changed = (pending_tac is not None and pending_tac != current_tac)
        old_tac = current_tac
        if tac_changed:
            current_tac = pending_tac
        pending_tac = None

        tgt_w = combined_target_weights(cfg.core_weight, current_tac, avail_risk)

        # ---------------------------------------------------------------------
        # EXECUTION PATH A: FULL INITIAL DEPLOYMENT OR ANNUAL FY CORE REBALANCE
        # ---------------------------------------------------------------------
        if is_first_day or (is_new_fy and cfg.core_weight > 0.0):
            tot_eq = max(0.0, cash + unsettled_cash + sum(total_qty(s) * px_map[s] for s in px_map) - tax_due)
            had_sell = False

            if cfg.separate_sleeves:
                core_tgt_each = (cfg.core_weight * tot_eq / len(avail_risk)) if avail_risk else 0.0
                tac_tgt = max(0.0, 1.0 - cfg.core_weight) * tot_eq

                # 1a) Trim overweight Core slots (relative ±5% band)
                for sym in ALL_ETFS:
                    if sym not in px_map:
                        continue
                    q_c = sleeve_qty("CORE", sym)
                    if q_c <= 0:
                        continue
                    if sym not in avail_risk:
                        exec_sell("CORE", sym, dt, px_map[sym], q_c)
                        had_sell = True
                    elif q_c * px_map[sym] > core_tgt_each * 1.05:
                        sq = min(q_c, int((q_c * px_map[sym] - core_tgt_each) // px_map[sym]))
                        if sq > 0:
                            exec_sell("CORE", sym, dt, px_map[sym], sq)
                            had_sell = True

                # 1b) Exit dropped Tactical holdings or trim overweight Tactical sleeve
                for sym in ALL_ETFS:
                    if sym not in px_map:
                        continue
                    q_t = sleeve_qty("TAC", sym)
                    if q_t <= 0:
                        continue
                    if sym != current_tac or tac_tgt <= 1e-6:
                        exec_sell("TAC", sym, dt, px_map[sym], q_t)
                        had_sell = True
                    elif q_t * px_map[sym] > tac_tgt * 1.05:
                        sq = min(q_t, int((q_t * px_map[sym] - tac_tgt) // px_map[sym]))
                        if sq > 0:
                            exec_sell("TAC", sym, dt, px_map[sym], sq)
                            had_sell = True

                # 2) Pay FY-end tax before buys
                if pay_or_raise_tax(dt, tax_due, px_map):
                    had_sell = True
                tax_due = 0.0

                # 3) Buy underweight Core & Tactical slots
                buys_sep: List[Tuple[str, str, float]] = []
                for sym in avail_risk:
                    cur_v = sleeve_qty("CORE", sym) * px_map[sym]
                    if is_first_day or cur_v < core_tgt_each * 0.95:
                        deficit = core_tgt_each - cur_v
                        if deficit > 150.0:
                            buys_sep.append(("CORE", sym, deficit))
                if current_tac and current_tac in px_map and tac_tgt > 150.0:
                    cur_v = sleeve_qty("TAC", current_tac) * px_map[current_tac]
                    if is_first_day or cur_v < tac_tgt * 0.95:
                        deficit = tac_tgt - cur_v
                        if deficit > 150.0:
                            buys_sep.append(("TAC", current_tac, deficit))

                if buys_sep and cash > 150.0:
                    tot_req = sum(d for _, _, d in buys_sep)
                    for slv, sym, req in buys_sep:
                        alloc = cash * (req / tot_req) if tot_req > cash else req
                        exec_buy(slv, sym, dt, px_map[sym], alloc)

            else:
                # Shared-Demat FIFO path (relative ±5% band matches BENCH_EW_4ETF 1:1)
                for sym in ALL_ETFS:
                    if sym not in px_map:
                        continue
                    cur_q = total_qty(sym)
                    cur_v = cur_q * px_map[sym]
                    tgt_v = tgt_w.get(sym, 0.0) * tot_eq
                    if tgt_v <= 1e-6 and cur_q > 0:
                        exec_sell("SHARED", sym, dt, px_map[sym], cur_q)
                        had_sell = True
                    elif tgt_v > 0.0 and cur_v > tgt_v * 1.05:
                        sq = min(cur_q, int((cur_v - tgt_v) // px_map[sym]))
                        if sq > 0:
                            exec_sell("SHARED", sym, dt, px_map[sym], sq)
                            had_sell = True

                if pay_or_raise_tax(dt, tax_due, px_map):
                    had_sell = True
                tax_due = 0.0

                buys: List[Tuple[str, float]] = []
                for sym, w_target in tgt_w.items():
                    if sym not in px_map or w_target <= 0:
                        continue
                    tgt_v = w_target * tot_eq
                    cur_v = total_qty(sym) * px_map[sym]
                    if is_first_day or cur_v < tgt_v * 0.95:
                        deficit = tgt_v - cur_v
                        if deficit > 150.0:
                            buys.append((sym, deficit))

                if buys and cash > 150.0:
                    tot_req = sum(b for _, b in buys)
                    for sym, req in buys:
                        alloc = cash * (req / tot_req) if tot_req > cash else req
                        exec_buy("SHARED", sym, dt, px_map[sym], alloc)

            sweep_mode = "FULL" if had_sell else None

        # ---------------------------------------------------------------------
        # EXECUTION PATH B: TARGETED WEEKLY / MONTHLY TACTICAL SWITCH
        # ---------------------------------------------------------------------
        elif tac_changed:
            tot_eq = max(0.0, cash + unsettled_cash + sum(total_qty(s) * px_map[s] for s in px_map) - tax_due)
            had_sell = False

            if cfg.separate_sleeves:
                for sym in ALL_ETFS:
                    if sym == current_tac or sym not in px_map:
                        continue
                    q_t = sleeve_qty("TAC", sym)
                    if q_t > 0:
                        exec_sell("TAC", sym, dt, px_map[sym], q_t)
                        had_sell = True
                if pay_or_raise_tax(dt, tax_due, px_map):
                    had_sell = True
                tax_due = 0.0
                if current_tac and current_tac in px_map and cash > 150.0:
                    exec_buy("TAC", current_tac, dt, px_map[current_tac], cash)
            else:
                if old_tac and old_tac in px_map and total_qty(old_tac) > 0:
                    keep_val = tgt_w.get(old_tac, 0.0) * tot_eq
                    cur_val = total_qty(old_tac) * px_map[old_tac]
                    if keep_val <= 1e-6:
                        exec_sell("SHARED", old_tac, dt, px_map[old_tac], total_qty(old_tac))
                        had_sell = True
                    elif cur_val - keep_val > 250.0:
                        sq = min(total_qty(old_tac), int((cur_val - keep_val) // px_map[old_tac]))
                        if sq > 0:
                            exec_sell("SHARED", old_tac, dt, px_map[old_tac], sq)
                            had_sell = True
                if pay_or_raise_tax(dt, tax_due, px_map):
                    had_sell = True
                tax_due = 0.0
                if current_tac and current_tac in px_map and cash > 150.0:
                    exec_buy("SHARED", current_tac, dt, px_map[current_tac], cash)

            sweep_mode = "TAC" if had_sell else None

        # ---------------------------------------------------------------------
        # EXECUTION PATH C: STANDALONE APRIL TAX & DAY T+2 SEBI 20% CASH SWEEP
        # ---------------------------------------------------------------------
        else:
            had_tax_sell = pay_or_raise_tax(dt, tax_due, px_map)
            tax_due = 0.0

            if sweep_mode is not None and released_t1 > 200.0:
                if cash > 200.0:
                    if sweep_mode == "TAC" and current_tac and current_tac in px_map:
                        slv = "TAC" if cfg.separate_sleeves else "SHARED"
                        exec_buy(slv, current_tac, dt, px_map[current_tac], cash)
                    elif cfg.separate_sleeves:
                        tot_eq = cash + unsettled_cash + sum(total_qty(s) * px_map[s] for s in px_map)
                        core_tgt_each = (cfg.core_weight * tot_eq / len(avail_risk)) if avail_risk else 0.0
                        tac_tgt = max(0.0, 1.0 - cfg.core_weight) * tot_eq
                        defs_sep: List[Tuple[str, str, float]] = []
                        for sym in avail_risk:
                            d_amt = core_tgt_each - sleeve_qty("CORE", sym) * px_map[sym]
                            if d_amt > 150.0:
                                defs_sep.append(("CORE", sym, d_amt))
                        if current_tac and current_tac in px_map and tac_tgt > 150.0:
                            d_amt = tac_tgt - sleeve_qty("TAC", current_tac) * px_map[current_tac]
                            if d_amt > 150.0:
                                defs_sep.append(("TAC", current_tac, d_amt))
                        if defs_sep:
                            tot_def = sum(d for _, _, d in defs_sep)
                            for slv, sym, d_amt in defs_sep:
                                exec_buy(slv, sym, dt, px_map[sym], cash * (d_amt / tot_def))
                    else:
                        tot_eq = cash + unsettled_cash + sum(total_qty(s) * px_map[s] for s in px_map)
                        defs: List[Tuple[str, float]] = []
                        for sym, w_target in tgt_w.items():
                            if sym not in px_map or w_target <= 0:
                                continue
                            d_amt = w_target * tot_eq - total_qty(sym) * px_map[sym]
                            if d_amt > 150.0:
                                defs.append((sym, d_amt))
                        if defs:
                            tot_def = sum(d for _, d in defs)
                            for sym, d_amt in defs:
                                exec_buy("SHARED", sym, dt, px_map[sym], cash * (d_amt / tot_def))
                if not had_tax_sell:
                    sweep_mode = None

            if had_tax_sell and sweep_mode is None:
                sweep_mode = "TAC" if (cfg.core_weight == 0.0 and current_tac) else "FULL"

        min_cash_seen = min(min_cash_seen, cash)

        # Mark-to-market EOD equity
        mtm = sum(total_qty(s) * px_map[s] for s in px_map)
        tot_eq = cash + unsettled_cash + mtm
        last_nav = max(1.0, tot_eq)
        if tot_eq > 0:
            for s in px_map:
                alloc_sums[s] += (total_qty(s) * px_map[s]) / tot_eq

        # Multiplicatively exact episode logging at dt Close (after switch executes)
        if cfg.core_weight == 0.0:
            if is_first_day:
                ep_sym = current_tac
                ep_start_dt = dt
                ep_start_nav = float(cfg.starting_capital)
            elif tac_changed and ep_sym is not None:
                ep_days = (
                    datetime.strptime(dt, "%Y-%m-%d").date()
                    - datetime.strptime(ep_start_dt, "%Y-%m-%d").date()
                ).days
                episodes.append(
                    {
                        "sym": ep_sym,
                        "start": ep_start_dt,
                        "end": dt,
                        "days": ep_days,
                        "ret_pct": (last_nav / ep_start_nav - 1.0) * 100.0 if ep_start_nav > 0 else 0.0,
                    }
                )
                ep_sym = current_tac
                ep_start_dt = dt
                ep_start_nav = last_nav

        merged_lots = (
            {s: core_lots[s] + tac_lots[s] for s in ALL_ETFS} if cfg.separate_sleeves else tac_lots
        )
        open_tax = (
            tax_ledger.estimate_unrealized_tax(merged_lots, px_map, dt, cfg.slippage_pct)
            if pay_taxes
            else 0.0
        )
        nav_points.append((dt, last_nav))
        post_points.append((dt, max(1.0, tot_eq - open_tax)))

        if dt in sig_dates and cfg.core_weight < 1.0:
            pending_tac = select_tactical_leader(dt, panels, cfg, current_tac)

    # Close final open episode at end of test
    if cfg.core_weight == 0.0 and ep_sym is not None and ep_start_dt != eval_dates[-1]:
        ep_days = (
            datetime.strptime(eval_dates[-1], "%Y-%m-%d").date()
            - datetime.strptime(ep_start_dt, "%Y-%m-%d").date()
        ).days
        episodes.append(
            {
                "sym": ep_sym,
                "start": ep_start_dt,
                "end": eval_dates[-1],
                "days": ep_days,
                "ret_pct": (last_nav / ep_start_nav - 1.0) * 100.0 if ep_start_nav > 0 else 0.0,
            }
        )

    nav_s = pd.Series([v for _, v in nav_points], index=[d for d, _ in nav_points], dtype=float)
    post_s = pd.Series([v for _, v in post_points], index=[d for d, _ in post_points], dtype=float)

    final_px = {s: float(close_df.loc[eval_dates[-1], s]) for s in ALL_ETFS if pd.notna(close_df.loc[eval_dates[-1], s])}
    merged_end = {s: core_lots[s] + tac_lots[s] for s in ALL_ETFS} if cfg.separate_sleeves else tac_lots
    open_tax_end = tax_ledger.estimate_unrealized_tax(merged_end, final_px, eval_dates[-1], cfg.slippage_pct) if pay_taxes else 0.0

    n_days = max(len(eval_dates), 1)
    stats: Dict[str, object] = {
        "orders": order_count,
        "avg_hold_d": int(round(float(np.mean(sell_hold_days)))) if sell_hold_days else len(eval_dates),
        "charges": int(round(total_charges)),
        "paid_tax": int(round(tax_ledger.total_tax_paid)),
        "open_tax": int(round(open_tax_end)),
        "min_cash": round(min_cash_seen, 2),
        "unpaid_tax": round(unpaid_tax_total, 2),
        "episodes": episodes,
        "alloc_pct": {s: round((alloc_sums[s] / n_days) * 100.0, 1) for s in ALL_ETFS},
    }
    return nav_s, post_s, stats


def eval_config_row(
    cfg: StressConfig,
    close_df: pd.DataFrame,
    panels: Dict[str, pd.DataFrame],
    eval_dates: List[str],
    h1_dates: List[str],
    h2_dates: List[str],
) -> Tuple[dict, pd.Series, pd.Series, Dict[str, object], Dict[str, object]]:
    pre_nav_s, _, pre_stats = simulate_unified_portfolio(close_df, panels, eval_dates, cfg, pay_taxes=False)
    nav_s, post_s, stats = simulate_unified_portfolio(close_df, panels, eval_dates, cfg, pay_taxes=True)
    m_nav = equity_metrics(nav_s)
    row = {
        "Variant": cfg.name,
        "Ord": stats["orders"],
        "Pre%": calc_cagr(pre_nav_s),
        "Post%": calc_cagr(post_s),
        "MaxDD%": m_nav["max_dd"],
        "Shp": m_nav["sharpe"],
        "Calm": m_nav["calmar"],
        "H1%": calc_cagr(nav_s.loc[h1_dates]),
        "H2%": calc_cagr(nav_s.loc[h2_dates]),
        "Chg": stats["charges"],
        "PaidTax": stats["paid_tax"],
        "OpenTax": stats["open_tax"],
    }
    return row, pre_nav_s, nav_s, pre_stats, stats


def compute_calendar_year_returns(nav_map: Dict[str, pd.Series]) -> pd.DataFrame:
    years = sorted({int(d[:4]) for s in nav_map.values() for d in s.index})
    eval_years = [y for y in years if y >= years[0] + 1]
    rows: List[dict] = []
    for name, s in nav_map.items():
        r: Dict[str, object] = {"Strategy": name}
        for yr in eval_years:
            prev_dates = [d for d in s.index if d.startswith(f"{yr - 1}-")]
            cur_dates = [d for d in s.index if d.startswith(f"{yr}-")]
            if prev_dates and cur_dates:
                ret = (float(s.loc[cur_dates[-1]]) / float(s.loc[prev_dates[-1]]) - 1.0) * 100.0
                r[str(yr)] = round(ret, 1)
            else:
                r[str(yr)] = 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Offline Top-1 ETF & Core-Satellite Robustness Stress Tester")
    parser.add_argument("--eval-years", type=int, default=6)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--slab-tax-rate", type=float, default=0.20)
    parser.add_argument("--baseline-csv", type=str, default="data/nifty200_baseline.csv")
    parser.add_argument("--cache-dir", type=str, default="data_cache/etf_1d")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--offline-cache", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_or_fetch_etf_universe(
        symbols=ALL_ETFS,
        cache_dir=Path(args.cache_dir),
        baseline_csv=Path(args.baseline_csv),
        eval_years=args.eval_years,
        offline_cache=args.offline_cache,
    )
    _, close_df, _, eval_dates, _ = prepare_etf_panels(raw_data, eval_years=args.eval_years)
    panels = build_lookback_panels(close_df)
    mid = len(eval_dates) // 2
    h1_dates, h2_dates = eval_dates[:mid], eval_dates[mid:]

    base_top1 = StressConfig(
        name="W_FRI_BASE",
        core_weight=0.0,
        freq="W",
        weekday=4,
        lookback="3M+6M",
        rank_buffer=1,
        starting_capital=args.capital,
        slab_tax_rate=args.slab_tax_rate,
    )

    global_min_cash = args.capital
    global_unpaid_tax = 0.0

    # =========================================================================
    # SUITE 1: TIMING & FREQUENCY ROBUSTNESS (MON-FRI, BIWEEKLY EVEN/ODD, M)
    # =========================================================================
    s1_configs = [
        replace(base_top1, name="W_MON", weekday=0),
        replace(base_top1, name="W_TUE", weekday=1),
        replace(base_top1, name="W_WED", weekday=2),
        replace(base_top1, name="W_THU", weekday=3),
        replace(base_top1, name="W_FRI_BASE", weekday=4),
        replace(base_top1, name="2W_FRI_EVEN", freq="2W", weekday=4, biweekly_phase=0),
        replace(base_top1, name="2W_FRI_ODD", freq="2W", weekday=4, biweekly_phase=1),
        replace(base_top1, name="M_EOM", freq="M"),
    ]
    s1_rows = []
    saved_navs: Dict[str, pd.Series] = {}
    base_top1_pre_stats: Dict[str, object] = {}
    base_top1_pre_nav: Optional[pd.Series] = None

    for cfg in s1_configs:
        row, pre_nav_s, nav_s, pre_stats, stats = eval_config_row(
            cfg, close_df, panels, eval_dates, h1_dates, h2_dates
        )
        s1_rows.append(row)
        global_min_cash = min(global_min_cash, float(stats["min_cash"]), float(pre_stats["min_cash"]))
        global_unpaid_tax += float(stats["unpaid_tax"])
        if cfg.name == "W_FRI_BASE":
            saved_navs["PURE_TOP1_W"] = nav_s
            base_top1_pre_stats = pre_stats
            base_top1_pre_nav = pre_nav_s
        elif cfg.name == "M_EOM":
            saved_navs["PURE_TOP1_M"] = nav_s

    s1_df = pd.DataFrame(s1_rows)
    wd_posts = [r["Post%"] for r in s1_rows[:5]]
    wd_dds = [r["MaxDD%"] for r in s1_rows[:5]]

    # =========================================================================
    # SUITE 2: LOOKBACK, BUFFER, FILTER & 2X SLIPPAGE PLATEAU
    # =========================================================================
    s2_configs = [
        replace(base_top1, name="LB_3M", lookback="3M"),
        replace(base_top1, name="LB_6M", lookback="6M"),
        replace(base_top1, name="LB_9M", lookback="9M"),
        replace(base_top1, name="LB_3M_6M_BASE", lookback="3M+6M"),
        replace(base_top1, name="LB_3M_6M_9M", lookback="3M+6M+9M"),
        replace(base_top1, name="BUF_0", rank_buffer=0),
        replace(base_top1, name="BUF_2", rank_buffer=2),
        replace(base_top1, name="NO_200DMA", require_above_200dma=False),
        replace(base_top1, name="NO_CASH_FLT", require_beat_cash=False),
        replace(base_top1, name="SLIP_0.30%", slippage_pct=0.0030),
    ]
    s2_rows = []
    for cfg in s2_configs:
        row, _, _, pre_stats, stats = eval_config_row(cfg, close_df, panels, eval_dates, h1_dates, h2_dates)
        s2_rows.append(row)
        global_min_cash = min(global_min_cash, float(stats["min_cash"]), float(pre_stats["min_cash"]))
        global_unpaid_tax += float(stats["unpaid_tax"])
    s2_df = pd.DataFrame(s2_rows)
    lb_posts = [r["Post%"] for r in s2_rows[:5]]

    # =========================================================================
    # SUITE 3: CORE-SATELLITE BLENDS (SHARED FIFO vs SEPARATE-DEMAT FIFO)
    # =========================================================================
    s3_configs = [
        replace(base_top1, name="PURE_EW_4ETF", core_weight=1.0),
        replace(base_top1, name="BLEND_70_30_W", core_weight=0.70, freq="W"),
        replace(base_top1, name="BLEND_50_50_W", core_weight=0.50, freq="W", separate_sleeves=False),
        replace(base_top1, name="BLEND_50_50_W_SEP", core_weight=0.50, freq="W", separate_sleeves=True),
        replace(base_top1, name="BLEND_50_50_M", core_weight=0.50, freq="M", separate_sleeves=False),
        replace(base_top1, name="BLEND_30_70_W", core_weight=0.30, freq="W"),
        replace(base_top1, name="PURE_TOP1_W", core_weight=0.0, freq="W"),
        replace(base_top1, name="PURE_TOP1_M", core_weight=0.0, freq="M"),
    ]
    s3_rows = []
    ew_pre_cagr = 0.0
    for cfg in s3_configs:
        row, pre_nav_s, nav_s, pre_stats, stats = eval_config_row(
            cfg, close_df, panels, eval_dates, h1_dates, h2_dates
        )
        s3_rows.append(row)
        global_min_cash = min(global_min_cash, float(stats["min_cash"]), float(pre_stats["min_cash"]))
        global_unpaid_tax += float(stats["unpaid_tax"])
        if cfg.name == "PURE_EW_4ETF":
            saved_navs[cfg.name] = nav_s
            ew_pre_cagr = calc_cagr(pre_nav_s)
        elif cfg.name in ("BLEND_50_50_W", "BLEND_50_50_W_SEP", "BLEND_50_50_M"):
            saved_navs[cfg.name] = nav_s
    s3_df = pd.DataFrame(s3_rows)

    nb_pre, _, _ = build_single_etf_benchmark(
        "NIFTYBEES", close_df, close_df, eval_dates, args.capital, args.slab_tax_rate
    )
    cal_order = {
        "BENCH_NIFTYBEES": nb_pre,
        "PURE_EW_4ETF": saved_navs["PURE_EW_4ETF"],
        "BLEND_50_50_W": saved_navs["BLEND_50_50_W"],
        "BLEND_50_50_M": saved_navs["BLEND_50_50_M"],
        "PURE_TOP1_W": saved_navs["PURE_TOP1_W"],
    }
    cal_df = compute_calendar_year_returns(cal_order)

    # =========================================================================
    # SUITE 4B: APPLES-TO-APPLES PRE-TAX EPISODE CONCENTRATION AUDIT
    # =========================================================================
    eps: List[Dict[str, object]] = base_top1_pre_stats.get("episodes", [])  # type: ignore[assignment]
    ep_df = pd.DataFrame(eps)

    s1_df.to_csv(out_dir / "stress_s1_timing.csv", index=False)
    s2_df.to_csv(out_dir / "stress_s2_lookback_ablation.csv", index=False)
    s3_df.to_csv(out_dir / "stress_s3_core_satellite.csv", index=False)
    cal_df.to_csv(out_dir / "stress_s4_calendar_years.csv", index=False)

    print(f"\n================ TOP-1 ETF ROBUSTNESS STRESS TEST ({eval_dates[0]} -> {eval_dates[-1]}) ================")
    print(
        f"Execution : Day T+1 CLOSE fills | 0.15% slip/side | "
        f"Global MinCash = Rs {global_min_cash:.2f} | UnpaidTax = Rs {global_unpaid_tax:.2f}"
    )

    print("\n--- SUITE 1: TIMING & FREQUENCY ROBUSTNESS (3M+6M, BUF=1) ---")
    print(s1_df.to_string(index=False))
    print(
        f"Weekday Plateau (Mon-Fri): PostCAGR Min={min(wd_posts):.1f}% | "
        f"Median={float(np.median(wd_posts)):.1f}% | Max={max(wd_posts):.1f}% | "
        f"MaxDD Range=[{min(wd_dds):.1f}%, {max(wd_dds):.1f}%]"
    )

    print("\n--- SUITE 2: LOOKBACK, BUFFER, FILTER & 2X SLIPPAGE PLATEAU (W_FRI) ---")
    print(s2_df.to_string(index=False))
    print(
        f"Lookback Plateau (3M..9M): PostCAGR Min={min(lb_posts):.1f}% | "
        f"Median={float(np.median(lb_posts)):.1f}% | Max={max(lb_posts):.1f}%"
    )

    print("\n--- SUITE 3: CORE-SATELLITE BLENDS (SHARED FIFO vs _SEP DISTINCT-TICKER FIFO) ---")
    print(s3_df.to_string(index=False))

    print("\n--- SUITE 4A: CALENDAR-YEAR NAV RETURNS (%) ---")
    print(cal_df.to_string(index=False))

    if not ep_df.empty and base_top1_pre_nav is not None:
        best_row = ep_df.loc[ep_df["ret_pct"].idxmax()]
        worst_row = ep_df.loc[ep_df["ret_pct"].idxmin()]
        win_rate = float((ep_df["ret_pct"] > 0).mean() * 100.0)
        med_ret = float(ep_df["ret_pct"].median())

        # Multiplicative sanity check against zero-tax shadow NAV
        prod_nav = float(args.capital) * float(np.prod(1.0 + ep_df["ret_pct"].to_numpy() / 100.0))
        recon_diff = abs(prod_nav - float(base_top1_pre_nav.iloc[-1]))

        b_start, b_end = str(best_row["start"]), str(best_row["end"])
        liq_r = float(close_df.loc[b_end, DEFENSIVE_ETF]) / float(close_df.loc[b_start, DEFENSIVE_ETF]) - 1.0
        best_r = float(best_row["ret_pct"]) / 100.0
        adj_end_pre_nav = float(base_top1_pre_nav.iloc[-1]) * ((1.0 + liq_r) / (1.0 + best_r))
        d0 = datetime.strptime(eval_dates[0], "%Y-%m-%d").date()
        d1 = datetime.strptime(eval_dates[-1], "%Y-%m-%d").date()
        yrs = max((d1 - d0).days / 365.25, 0.1)
        ex_best_pre_cagr = ((adj_end_pre_nav / float(args.capital)) ** (1.0 / yrs) - 1.0) * 100.0

        print("\n--- SUITE 4B: PURE_TOP1_W PRE-TAX EPISODE CONCENTRATION AUDIT ---")
        print(
            f"Episodes: {len(ep_df)} | WinRate: {win_rate:.1f}% | MedRet: {med_ret:+.1f}% | "
            f"AvgDays: {ep_df['days'].mean():.0f}d | EpReconDiff: Rs {recon_diff:.2f}"
        )
        print(
            f"Best Ep : {best_row['sym']} ({b_start} -> {b_end}, {int(best_row['days'])}d): "
            f"{float(best_row['ret_pct']):+.1f}%"
        )
        print(
            f"Worst Ep: {worst_row['sym']} ({worst_row['start']} -> {worst_row['end']}, {int(worst_row['days'])}d): "
            f"{float(worst_row['ret_pct']):+.1f}%"
        )
        print(
            f"Ex-Best-Episode Pre-Tax CAGR (best run -> LIQUIDCASE): {ex_best_pre_cagr:.1f}% "
            f"(vs Full Pre-Tax {calc_cagr(base_top1_pre_nav):.1f}% | PURE_EW_4ETF Pre-Tax {ew_pre_cagr:.1f}%)"
        )
    print("===========================================================================================\n")


if __name__ == "__main__":
    main()
