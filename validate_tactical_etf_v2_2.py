#!/usr/bin/env python3
"""
Tactical ETF Rotation v2.2.1 — Permanent Defensive Core + Quarterly Equity Rotation
===================================================================================
Architecture:
  - Permanent 25% GOLDBEES floor + >=15% LIQUIDCASE minimum buffer
  - Quarterly 60% max Equity Rotation (Mar / Jun / Sep / Dec quarter-end signals):
      Tier 1 (BULL & N_elig >= 2): 60% Equity (2x30%) + 25% Gold + 15% Liquid
      Tier 2 (Transition / Narrow): 30% Equity (1x30%) + 25% Gold + 45% Liquid
      Tier 3 (BEAR & N_elig == 0):  0% Equity          + 25% Gold + 75% Liquid
  - Regime-Aware Entry / Continuation Gates:
      New Entry   : Score > 0.0 AND E_short > 0.0 AND Close > SMA200
      Held (BULL) : Score > -0.25 AND Close > 0.98 * SMA200
      Held (BEAR) : Score > 0.0   AND Close > SMA200 (no negative-momentum hold in BEAR)
  - Full FY 2026-27 FIFO Tax Engine (15/45/75/100% Advance Tax, T-1 pre-funding,
    recursive convergence, 8-yr loss expiry, New Regime 87A + marginal relief)
  - 3 Continuous Live Windows: P1 (2015-2020), P2 OOS Holdout (2020-2023), P3 (2023-2026)
  - Built-in 11-test --self-test suite

Dependencies: pandas, numpy (optional: yfinance for --fetch-yf)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# =============================================================================
# 1. UNIVERSE, TAX BUCKETS, COSTS & VALIDATION WINDOWS
# =============================================================================

EQUITY_ETFS = ["NIFTYBEES", "JUNIORBEES", "MID150BEES", "MOM30IETF"]
DEFENSIVE_ETFS = ["GOLDBEES", "LIQUIDCASE"]
ALL_ETFS = EQUITY_ETFS + DEFENSIVE_ETFS

SHORT_NAMES: Dict[str, str] = {
    "NIFTYBEES": "NIF",
    "JUNIORBEES": "JUN",
    "MID150BEES": "MID",
    "MOM30IETF": "MOM",
    "GOLDBEES": "GLD",
    "LIQUIDCASE": "LIQ",
}

TAX_BUCKET: Dict[str, str] = {
    "NIFTYBEES": "equity",
    "JUNIORBEES": "equity",
    "MID150BEES": "equity",
    "MOM30IETF": "equity",
    "GOLDBEES": "gold",
    "LIQUIDCASE": "liquid",
}

SLIPPAGE_BPS: Dict[str, float] = {
    "NIFTYBEES": 10.0,
    "JUNIORBEES": 10.0,
    "GOLDBEES": 10.0,
    "MID150BEES": 15.0,
    "MOM30IETF": 15.0,
    "LIQUIDCASE": 3.0,
}

ETF_LISTING_DATES: Dict[str, str] = {
    "NIFTYBEES": "2002-01-08",
    "JUNIORBEES": "2003-02-21",
    "GOLDBEES": "2007-03-19",
    "MID150BEES": "2019-02-21",
    "MOM30IETF": "2022-08-16",
    "LIQUIDCASE": "2024-01-24",
}

TRI_PROXY_ANNUAL_TD: Dict[str, float] = {
    "NIFTYBEES": 0.0005,
    "JUNIORBEES": 0.0020,
    "MID150BEES": 0.0025,
    "MOM30IETF": 0.0080,
    "GOLDBEES": 0.0050,
    "LIQUIDCASE": 0.0025,
}

# Continuous 3-period coverage; P2 is the untouched 2020-2023 live 3-ETF OOS holdout
VALIDATION_PERIODS: List[Tuple[str, str, Optional[str], bool]] = [
    ("P1_2015_2020_NoBackfill",   "2015-01-01", "2020-08-24", False),
    ("P2_2020_2023_Live3ETF_OOS", "2020-08-25", "2023-08-21", False),
    ("P3_2022_LiveETFs",          "2022-08-16", None,         True),
]


@dataclass
class StrategyConfig:
    initial_capital: float = 500_000.0
    short_lb: int = 126
    long_lb: int = 252
    sma_window: int = 200
    vol_floor: float = 0.12
    macro_deadband: float = 0.02
    held_sma_buffer: float = 0.02
    held_score_exit_floor: float = -0.25  # Applied strictly in BULL regime
    hysteresis_gap: float = 0.25
    drift_band: float = 0.10
    kept_sleeve_tolerance: float = 0.05   # Applied strictly on partial swaps (held_set != target_set)
    gold_floor: float = 0.25
    liquid_floor: float = 0.15
    max_equity_weight: float = 0.60
    ltcg_buffer_min_days: int = 320
    ltcg_buffer_min_gain: float = 0.05
    ltcg_buffer_min_weight: float = 0.25
    static_rebal_min_days: int = 370      # LTCG-safe annual interval (avoids 365-day STCG trap)
    static_rebal_drift_band: float = 0.03
    tax_regime: str = "flat_30"           # "flat_30" or "new_regime_zero_other"
    surcharge_rate: float = 0.0
    cess_rate: float = 0.04
    equity_ltcg_exemption: float = 125_000.0
    epi_100: bool = False
    include_mom30: bool = True
    cash_reserve_pct: float = 0.005

    def __post_init__(self) -> None:
        total_w = self.max_equity_weight + self.gold_floor + self.liquid_floor
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(
                f"Portfolio sleeve weights must sum to 1.0, got {total_w:.4f} "
                f"(eq={self.max_equity_weight}, gold={self.gold_floor}, liq={self.liquid_floor})"
            )
        if not (0.0 <= self.max_equity_weight <= 1.0 and 0.0 <= self.gold_floor <= 1.0 and 0.0 <= self.liquid_floor <= 1.0):
            raise ValueError("Sleeve weights must lie within [0.0, 1.0].")
        if not (0 < self.short_lb < self.long_lb):
            raise ValueError(f"Require 0 < short_lb < long_lb, got {self.short_lb} and {self.long_lb}.")


@dataclass
class RawSpanInfo:
    ticker: str
    first_bar: Optional[str]
    last_bar: Optional[str]
    bars: int
    missing_close: int
    missing_open: int
    worst_1d_drop_pct: Optional[float]
    note: str = "-"


# =============================================================================
# 2. ANGEL ONE 2026 CHARGES & INDIAN STATUTORY TAX CALENDAR
# =============================================================================

@dataclass
class TradeCharges:
    brokerage: float
    stt: float              # Non-deductible under Indian IT Act
    stamp_duty: float       # Buy only, deductible
    exchange_txn: float     # Deductible
    sebi_fee: float         # Deductible
    gst: float              # 18% on brokerage + exchange + sebi, deductible
    dp_charge: float        # Sell only, Rs 20 + 18% GST per ISIN/day, deductible

    @property
    def total(self) -> float:
        return (
            self.brokerage + self.stt + self.stamp_duty
            + self.exchange_txn + self.sebi_fee + self.gst + self.dp_charge
        )

    @property
    def tax_deductible(self) -> float:
        return self.total - self.stt


def calc_angel_one_charges(
    ticker: str,
    side: str,
    trade_value: float,
    charge_dp_today: bool = True,
) -> TradeCharges:
    if trade_value <= 0.0:
        return TradeCharges(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    brokerage = min(trade_value, max(5.0, min(20.0, 0.001 * trade_value)))
    bucket = TAX_BUCKET[ticker]

    stt = (0.00001 * trade_value) if (side == "SELL" and bucket == "equity") else 0.0
    stamp_duty = (0.00015 * trade_value) if side == "BUY" else 0.0
    exchange_txn = 0.0000297 * trade_value
    sebi_fee = 0.000001 * trade_value
    gst = 0.18 * (brokerage + exchange_txn + sebi_fee)
    dp_charge = (20.0 * 1.18) if (side == "SELL" and charge_dp_today) else 0.0

    return TradeCharges(brokerage, stt, stamp_duty, exchange_txn, sebi_fee, gst, dp_charge)


def get_indian_fy(d: date) -> int:
    return d.year + 1 if d.month >= 4 else d.year


def is_long_term_holding(buy_date: date, sell_date: date) -> bool:
    """Strictly more than 12 calendar months; leap-day safe."""
    try:
        anniversary = date(buy_date.year + 1, buy_date.month, buy_date.day)
    except ValueError:
        anniversary = date(buy_date.year + 1, 2, 28)
    return sell_date > anniversary


def advance_tax_schedule_for_fy(fy_end_year: int) -> List[Tuple[date, float]]:
    fy_start = fy_end_year - 1
    return [
        (date(fy_start, 6, 15), 0.15),
        (date(fy_start, 9, 15), 0.45),
        (date(fy_start, 12, 15), 0.75),
        (date(fy_end_year, 3, 15), 1.00),
    ]


def calc_new_regime_fy2627_slab_tax(normal_income: float) -> float:
    if normal_income <= 400_000.0:
        return 0.0
    slabs = [
        (400_000.0, 0.00),
        (800_000.0, 0.05),
        (1_200_000.0, 0.10),
        (1_600_000.0, 0.15),
        (2_000_000.0, 0.20),
        (2_400_000.0, 0.25),
        (float("inf"), 0.30),
    ]
    tax = 0.0
    prev_cap = 0.0
    for cap, rate in slabs:
        if normal_income <= prev_cap:
            break
        taxable_band = min(normal_income, cap) - prev_cap
        tax += taxable_band * rate
        prev_cap = cap
    return tax


# =============================================================================
# 3. FIFO LOT LEDGER & FY 2026-27 TAX ENGINE
# =============================================================================

@dataclass
class TaxLot:
    buy_date: date
    qty: int
    buy_price: float
    deductible_cost_per_unit: float


@dataclass
class FIFOTaxEngine:
    cfg: StrategyConfig
    lots: Dict[str, deque] = field(default_factory=lambda: {t: deque() for t in ALL_ETFS})

    fy_gains: Dict[str, float] = field(default_factory=lambda: {
        "eq_stcg": 0.0,
        "eq_ltcg": 0.0,
        "gold_stcg": 0.0,
        "gold_ltcg": 0.0,
        "liq_stcg": 0.0,
    })

    cf_ltcl: deque = field(default_factory=deque)
    cf_stcl: deque = field(default_factory=deque)

    current_fy: Optional[int] = None
    tax_paid_this_fy: float = 0.0
    total_tax_paid: float = 0.0
    total_tax_refunded: float = 0.0
    pending_refunds: List[Tuple[date, float]] = field(default_factory=list)

    def reset_for_new_fy(self, new_fy: int) -> None:
        self.current_fy = new_fy
        for k in self.fy_gains:
            self.fy_gains[k] = 0.0
        self.tax_paid_this_fy = 0.0
        while self.cf_ltcl and (new_fy - self.cf_ltcl[0][0]) > 8:
            self.cf_ltcl.popleft()
        while self.cf_stcl and (new_fy - self.cf_stcl[0][0]) > 8:
            self.cf_stcl.popleft()

    def add_lot(self, ticker: str, buy_date: date, qty: int, buy_price: float, deductible_cost: float) -> None:
        if qty <= 0:
            return
        self.lots[ticker].append(TaxLot(buy_date, qty, buy_price, deductible_cost / qty))

    def held_qty(self, ticker: str) -> int:
        return sum(lot.qty for lot in self.lots[ticker])

    def record_sell(
        self,
        ticker: str,
        sell_date: date,
        sell_qty: int,
        sell_price: float,
        deductible_sell_cost: float,
    ) -> float:
        if sell_qty <= 0:
            return 0.0

        remaining = sell_qty
        cost_per_unit_sell = deductible_sell_cost / sell_qty
        bucket = TAX_BUCKET[ticker]
        total_realized = 0.0

        while remaining > 0 and self.lots[ticker]:
            lot = self.lots[ticker][0]
            matched = min(remaining, lot.qty)
            gain = (
                (sell_price - lot.buy_price) * matched
                - matched * lot.deductible_cost_per_unit
                - matched * cost_per_unit_sell
            )
            total_realized += gain

            if bucket == "liquid":
                self.fy_gains["liq_stcg"] += gain
            elif bucket == "gold":
                if is_long_term_holding(lot.buy_date, sell_date):
                    self.fy_gains["gold_ltcg"] += gain
                else:
                    self.fy_gains["gold_stcg"] += gain
            else:
                if is_long_term_holding(lot.buy_date, sell_date):
                    self.fy_gains["eq_ltcg"] += gain
                else:
                    self.fy_gains["eq_stcg"] += gain

            lot.qty -= matched
            remaining -= matched
            if lot.qty == 0:
                self.lots[ticker].popleft()

        return total_realized

    @staticmethod
    def _absorb_from_queue(queue: deque, amount_needed: float) -> float:
        absorbed = 0.0
        while amount_needed > 1e-9 and queue:
            origin_fy, avail = queue[0]
            used = min(avail, amount_needed)
            absorbed += used
            amount_needed -= used
            avail -= used
            if avail <= 1e-9:
                queue.popleft()
            else:
                queue[0] = (origin_fy, avail)
        return absorbed

    def compute_fy_tax(self, commit: bool = False) -> float:
        g = self.fy_gains
        pos_eq_st = max(0.0, g["eq_stcg"])
        pos_eq_lt = max(0.0, g["eq_ltcg"])
        pos_au_st = max(0.0, g["gold_stcg"])
        pos_au_lt = max(0.0, g["gold_ltcg"])
        pos_lq_st = max(0.0, g["liq_stcg"])

        cur_ltcl = abs(min(0.0, g["eq_ltcg"])) + abs(min(0.0, g["gold_ltcg"]))
        cur_stcl = (
            abs(min(0.0, g["eq_stcg"]))
            + abs(min(0.0, g["gold_stcg"]))
            + abs(min(0.0, g["liq_stcg"]))
        )

        q_ltcl = self.cf_ltcl if commit else deque(self.cf_ltcl)
        q_stcl = self.cf_stcl if commit else deque(self.cf_stcl)

        # 1) Mandatory current-year LTCL -> gold_ltcg first, then eq_ltcg
        u = min(cur_ltcl, pos_au_lt); pos_au_lt -= u; cur_ltcl -= u
        u = min(cur_ltcl, pos_eq_lt); pos_eq_lt -= u; cur_ltcl -= u

        # 2) STCL set-off priority (highest marginal rate first)
        if self.cfg.tax_regime == "flat_30":
            slab_first = True
        else:
            slab_first = (pos_au_st + pos_lq_st) > 1_600_000.0

        if slab_first:
            u = min(cur_stcl, pos_au_st); pos_au_st -= u; cur_stcl -= u
            u = min(cur_stcl, pos_lq_st); pos_lq_st -= u; cur_stcl -= u
            u = min(cur_stcl, pos_eq_st); pos_eq_st -= u; cur_stcl -= u
        else:
            u = min(cur_stcl, pos_eq_st); pos_eq_st -= u; cur_stcl -= u
            u = min(cur_stcl, pos_au_st); pos_au_st -= u; cur_stcl -= u
            u = min(cur_stcl, pos_lq_st); pos_lq_st -= u; cur_stcl -= u

        u = min(cur_stcl, pos_au_lt); pos_au_lt -= u; cur_stcl -= u
        u = min(cur_stcl, pos_eq_lt); pos_eq_lt -= u; cur_stcl -= u

        # 3) Brought-forward LTCL -> remaining LTCG only
        pos_au_lt -= self._absorb_from_queue(q_ltcl, pos_au_lt)
        pos_eq_lt -= self._absorb_from_queue(q_ltcl, pos_eq_lt)

        # 4) Brought-forward STCL -> remaining STCG then LTCG
        if slab_first:
            pos_au_st -= self._absorb_from_queue(q_stcl, pos_au_st)
            pos_lq_st -= self._absorb_from_queue(q_stcl, pos_lq_st)
            pos_eq_st -= self._absorb_from_queue(q_stcl, pos_eq_st)
        else:
            pos_eq_st -= self._absorb_from_queue(q_stcl, pos_eq_st)
            pos_au_st -= self._absorb_from_queue(q_stcl, pos_au_st)
            pos_lq_st -= self._absorb_from_queue(q_stcl, pos_lq_st)

        pos_au_lt -= self._absorb_from_queue(q_stcl, pos_au_lt)
        pos_eq_lt -= self._absorb_from_queue(q_stcl, pos_eq_lt)

        if commit and self.current_fy is not None:
            if cur_ltcl > 1e-6:
                q_ltcl.append((self.current_fy, cur_ltcl))
            if cur_stcl > 1e-6:
                q_stcl.append((self.current_fy, cur_stcl))

        # 5) Compute Normal + Special-Rate Tax
        normal_inc = pos_au_st + pos_lq_st
        if self.cfg.tax_regime == "flat_30":
            slab_tax = 0.30 * normal_inc
            taxable_eq_lt = max(0.0, pos_eq_lt - self.cfg.equity_ltcg_exemption)
            special_tax = 0.20 * pos_eq_st + 0.125 * pos_au_lt + 0.125 * taxable_eq_lt
            tax_base = slab_tax + special_tax
        else:
            total_income = normal_inc + pos_eq_st + pos_au_lt + pos_eq_lt
            slab_tax = calc_new_regime_fy2627_slab_tax(normal_inc)
            if total_income <= 1_200_000.0:
                slab_tax = max(0.0, slab_tax - min(60_000.0, slab_tax))
            else:
                slab_tax = min(slab_tax, max(0.0, total_income - 1_200_000.0))

            unexhausted_basic = max(0.0, 400_000.0 - normal_inc)
            u = min(unexhausted_basic, pos_eq_st); pos_eq_st -= u; unexhausted_basic -= u
            u = min(unexhausted_basic, pos_au_lt); pos_au_lt -= u; unexhausted_basic -= u
            u = min(unexhausted_basic, pos_eq_lt); pos_eq_lt -= u; unexhausted_basic -= u

            taxable_eq_lt = max(0.0, pos_eq_lt - self.cfg.equity_ltcg_exemption)
            special_tax = 0.20 * pos_eq_st + 0.125 * pos_au_lt + 0.125 * taxable_eq_lt
            tax_base = slab_tax + special_tax

        return tax_base * (1.0 + self.cfg.surcharge_rate) * (1.0 + self.cfg.cess_rate)

    def estimate_terminal_liquidation_drag(
        self,
        as_of: date,
        close_prices: Dict[str, float],
    ) -> Tuple[float, float]:
        shadow = FIFOTaxEngine(
            cfg=self.cfg,
            lots={
                t: deque(
                    TaxLot(l.buy_date, l.qty, l.buy_price, l.deductible_cost_per_unit)
                    for l in q
                )
                for t, q in self.lots.items()
            },
            fy_gains=dict(self.fy_gains),
            cf_ltcl=deque(self.cf_ltcl),
            cf_stcl=deque(self.cf_stcl),
            current_fy=self.current_fy,
            tax_paid_this_fy=self.tax_paid_this_fy,
        )
        exit_friction = 0.0
        for t in ALL_ETFS:
            qty = shadow.held_qty(t)
            px = close_prices.get(t, np.nan)
            if qty <= 0 or np.isnan(px) or px <= 0:
                continue
            slip = SLIPPAGE_BPS[t] / 10_000.0
            exec_px = px * (1.0 - slip)
            gross = qty * exec_px
            ch = calc_angel_one_charges(t, "SELL", gross, charge_dp_today=True)
            exit_friction += qty * (px - exec_px) + ch.total
            shadow.record_sell(t, as_of, qty, exec_px, ch.tax_deductible)

        total_fy_tax = shadow.compute_fy_tax(commit=False)
        return exit_friction, (total_fy_tax - self.tax_paid_this_fy)


# =============================================================================
# 4. PORTFOLIO EXECUTION ENGINE (ZERO-STRANDED-CASH DRIFT & SWAP SHIELD)
# =============================================================================

@dataclass
class PendingBuyTranche:
    target_rupees: Dict[str, float]


@dataclass
class BacktestResult:
    name: str
    equity_curve: pd.Series
    post_liq_terminal_value: float
    cagr: float
    post_liq_cagr: float
    max_drawdown: float
    calmar: float
    sharpe: float
    annual_turnover_pct: float
    total_charges: float
    total_slippage: float
    total_tax_paid: float
    trades_count: int
    signal_log: List[Dict[str, Any]] = field(default_factory=list)
    fill_log: List[Dict[str, Any]] = field(default_factory=list)


class PortfolioSimulator:
    def __init__(self, cfg: StrategyConfig, record_logs: bool = False) -> None:
        self.cfg = cfg
        self.record_logs = record_logs
        self.tax = FIFOTaxEngine(cfg=cfg)
        self.free_cash: float = cfg.initial_capital
        self.pending_t1_tax_cash: float = 0.0
        self.pending_t2_cash: float = 0.0
        self.pending_t2_buys: Optional[PendingBuyTranche] = None
        self.dp_charged_today: set = set()

        self.total_charges: float = 0.0
        self.total_slippage: float = 0.0
        self.total_traded_value: float = 0.0
        self.trades_count: int = 0
        self.macro_state: Optional[str] = None
        self.paid_cutoffs: set = set()
        self.prefunded_cutoffs: set = set()
        self.prefunded_fy_ends: set = set()

        self.signal_log: List[Dict[str, Any]] = []
        self.fill_log: List[Dict[str, Any]] = []

    def _holdings_value(self, val_prices: Dict[str, float]) -> float:
        return sum(
            self.tax.held_qty(t) * val_prices[t]
            for t in ALL_ETFS
            if t in val_prices and not np.isnan(val_prices[t]) and val_prices[t] > 0
        )

    def tradable_nav(self, val_prices: Dict[str, float]) -> float:
        return self._holdings_value(val_prices) + self.free_cash + self.pending_t2_cash

    def total_nav(self, val_prices: Dict[str, float]) -> float:
        pending_refund_val = sum(amt for _, amt in self.tax.pending_refunds)
        return self.tradable_nav(val_prices) + self.pending_t1_tax_cash + pending_refund_val

    def execute_sell(
        self,
        ticker: str,
        qty: int,
        ref_price: float,
        dt: date,
        immediate_cash_pct: float,
        to_t1_tax_bucket: bool = False,
        reason: str = "REBAL",
    ) -> float:
        qty = min(qty, self.tax.held_qty(ticker))
        if qty <= 0 or np.isnan(ref_price) or ref_price <= 0:
            return 0.0

        slip = SLIPPAGE_BPS[ticker] / 10_000.0
        exec_px = ref_price * (1.0 - slip)
        gross = qty * exec_px
        slip_rupees = qty * (ref_price - exec_px)
        self.total_slippage += slip_rupees

        charge_dp = ticker not in self.dp_charged_today
        ch = calc_angel_one_charges(ticker, "SELL", gross, charge_dp_today=charge_dp)
        if charge_dp:
            self.dp_charged_today.add(ticker)

        realized = self.tax.record_sell(ticker, dt, qty, exec_px, ch.tax_deductible)

        net_proceeds = gross - ch.total
        if net_proceeds < 0.0:
            self.free_cash += net_proceeds
        elif to_t1_tax_bucket:
            self.pending_t1_tax_cash += net_proceeds
        else:
            self.free_cash += net_proceeds * immediate_cash_pct
            self.pending_t2_cash += net_proceeds * (1.0 - immediate_cash_pct)

        self.total_charges += ch.total
        self.total_traded_value += gross
        self.trades_count += 1

        if self.record_logs:
            self.fill_log.append({
                "Date": dt.isoformat(),
                "Event": reason,
                "Side": "SELL",
                "Ticker": ticker,
                "Qty": qty,
                "ExecPx": round(exec_px, 2),
                "Value": round(gross, 2),
                "Charges": round(ch.total, 2),
                "Slippage": round(slip_rupees, 2),
                "RealizedPnL": round(realized, 2),
            })
        return net_proceeds

    def execute_buy(
        self,
        ticker: str,
        budget_rupees: float,
        ref_price: float,
        dt: date,
        reason: str = "REBAL",
    ) -> float:
        if budget_rupees <= 10.0 or np.isnan(ref_price) or ref_price <= 0:
            return 0.0

        slip = SLIPPAGE_BPS[ticker] / 10_000.0
        exec_px = ref_price * (1.0 + slip)

        max_spend = min(budget_rupees, self.free_cash)
        qty = int(max_spend // exec_px)
        while qty > 0:
            gross = qty * exec_px
            ch = calc_angel_one_charges(ticker, "BUY", gross, charge_dp_today=False)
            if gross + ch.total <= max_spend + 1e-6:
                break
            qty -= 1

        if qty <= 0:
            return 0.0

        gross = qty * exec_px
        ch = calc_angel_one_charges(ticker, "BUY", gross, charge_dp_today=False)
        slip_rupees = qty * (exec_px - ref_price)
        self.free_cash -= (gross + ch.total)
        self.total_slippage += slip_rupees
        self.total_charges += ch.total
        self.total_traded_value += gross
        self.trades_count += 1

        self.tax.add_lot(ticker, dt, qty, exec_px, ch.tax_deductible)

        if self.record_logs:
            self.fill_log.append({
                "Date": dt.isoformat(),
                "Event": reason,
                "Side": "BUY",
                "Ticker": ticker,
                "Qty": qty,
                "ExecPx": round(exec_px, 2),
                "Value": round(gross, 2),
                "Charges": round(ch.total, 2),
                "Slippage": round(slip_rupees, 2),
                "RealizedPnL": 0.0,
            })
        return gross + ch.total

    def unlock_settlements_and_fill(self, dt: date, exec_prices: Dict[str, float]) -> None:
        if self.pending_t1_tax_cash > 0:
            self.free_cash += self.pending_t1_tax_cash
            self.pending_t1_tax_cash = 0.0

        if self.pending_t2_cash > 0:
            self.free_cash += self.pending_t2_cash
            self.pending_t2_cash = 0.0

        if self.pending_t2_buys is not None:
            targets = self.pending_t2_buys.target_rupees
            self.pending_t2_buys = None
            total_req = sum(max(0.0, v) for v in targets.values())
            if total_req > 0 and self.free_cash > 10.0:
                scale = min(1.0, self.free_cash / total_req)
                for t, req in targets.items():
                    px = exec_prices.get(t, np.nan)
                    if req > 10.0 and not np.isnan(px) and px > 0:
                        self.execute_buy(t, req * scale, px, dt, reason="T+2_FILL")

    def credit_matured_refunds(self, dt: date) -> None:
        still_pending = []
        for pay_dt, amt in self.tax.pending_refunds:
            if dt >= pay_dt:
                self.free_cash += amt
                self.tax.total_tax_refunded += amt
            else:
                still_pending.append((pay_dt, amt))
        self.tax.pending_refunds = still_pending

    def _liquidate_for_cash(
        self,
        shortfall: float,
        dt: date,
        exec_prices: Dict[str, float],
        to_t1_tax_bucket: bool = False,
    ) -> float:
        raised = 0.0
        for def_t in ("LIQUIDCASE", "GOLDBEES"):
            rem = shortfall - raised
            if rem <= 1e-6:
                return raised
            held = self.tax.held_qty(def_t)
            px = exec_prices.get(def_t, np.nan)
            if held > 0 and not np.isnan(px) and px > 0:
                est_qty = min(held, int(np.ceil((rem * 1.03) / px)))
                raised += max(
                    0.0,
                    self.execute_sell(def_t, est_qty, px, dt, 1.0, to_t1_tax_bucket, reason="TAX_SELL"),
                )

        rem = shortfall - raised
        if rem > 1e-6:
            eq_vals = {
                t: self.tax.held_qty(t) * exec_prices[t]
                for t in EQUITY_ETFS
                if self.tax.held_qty(t) > 0
                and t in exec_prices
                and not np.isnan(exec_prices[t])
                and exec_prices[t] > 0
            }
            tot_eq = sum(eq_vals.values())
            if tot_eq > 0:
                for t, val in eq_vals.items():
                    share_need = rem * (val / tot_eq) * 1.04
                    est_qty = min(self.tax.held_qty(t), int(np.ceil(share_need / exec_prices[t])))
                    raised += max(
                        0.0,
                        self.execute_sell(t, est_qty, exec_prices[t], dt, 1.0, to_t1_tax_bucket, reason="TAX_SELL"),
                    )
        return raised

    def _converge_tax_cash(
        self,
        target_cum_fraction: float,
        dt: date,
        exec_prices: Dict[str, float],
        to_t1_tax_bucket: bool,
    ) -> float:
        for _ in range(6):
            ytd_tax = self.tax.compute_fy_tax(commit=False)
            due = max(0.0, ytd_tax * target_cum_fraction - self.tax.tax_paid_this_fy)
            avail = self.free_cash + (self.pending_t1_tax_cash if to_t1_tax_bucket else 0.0)
            shortfall = due - avail
            if shortfall <= 1.0:
                return due
            raised = self._liquidate_for_cash(shortfall, dt, exec_prices, to_t1_tax_bucket)
            if raised <= 1e-6:
                return due
        ytd_tax = self.tax.compute_fy_tax(commit=False)
        return max(0.0, ytd_tax * target_cum_fraction - self.tax.tax_paid_this_fy)

    def handle_tax_events(
        self,
        dt: date,
        next_dt: Optional[date],
        next_next_dt: Optional[date],
        exec_prices: Dict[str, float],
    ) -> None:
        fy = get_indian_fy(dt)
        if self.tax.current_fy is None:
            self.tax.reset_for_new_fy(fy)

        schedule = advance_tax_schedule_for_fy(fy)

        if next_dt is not None:
            for cutoff, cum_frac in schedule:
                key = (fy, cutoff)
                if dt < cutoff <= next_dt and key not in self.prefunded_cutoffs and key not in self.paid_cutoffs:
                    self.prefunded_cutoffs.add(key)
                    ytd_tax = self.tax.compute_fy_tax(commit=False)
                    if ytd_tax >= 10_000.0 or cutoff.month == 3:
                        self._converge_tax_cash(cum_frac, dt, exec_prices, to_t1_tax_bucket=True)

        for cutoff, cum_frac in schedule:
            key = (fy, cutoff)
            if dt >= cutoff and key not in self.paid_cutoffs:
                self.paid_cutoffs.add(key)
                ytd_tax = self.tax.compute_fy_tax(commit=False)
                if ytd_tax >= 10_000.0 or cutoff.month == 3:
                    due = self._converge_tax_cash(cum_frac, dt, exec_prices, to_t1_tax_bucket=False)
                    if due > 1.0:
                        paid = min(self.free_cash, due)
                        self.free_cash -= paid
                        self.tax.tax_paid_this_fy += paid
                        self.tax.total_tax_paid += paid

        is_penultimate_fy_day = (
            next_dt is not None
            and next_next_dt is not None
            and get_indian_fy(next_dt) == fy
            and get_indian_fy(next_next_dt) > fy
        )
        if is_penultimate_fy_day and fy not in self.prefunded_fy_ends:
            self.prefunded_fy_ends.add(fy)
            self._converge_tax_cash(1.00, dt, exec_prices, to_t1_tax_bucket=True)

        is_fy_end = (next_dt is not None) and (get_indian_fy(next_dt) > fy)
        if is_fy_end:
            self._converge_tax_cash(1.00, dt, exec_prices, to_t1_tax_bucket=False)
            final_tax = self.tax.compute_fy_tax(commit=True)
            residual_due = final_tax - self.tax.tax_paid_this_fy
            if residual_due > 1.0:
                paid = min(self.free_cash, residual_due)
                self.free_cash -= paid
                self.tax.tax_paid_this_fy += paid
                self.tax.total_tax_paid += paid
            elif residual_due < -1.0:
                self.tax.pending_refunds.append((date(fy, 7, 31), abs(residual_due)))

            self.tax.reset_for_new_fy(get_indian_fy(next_dt))

    def rebalance_to_weights(
        self,
        target_weights: Dict[str, float],
        dt: date,
        exec_prices: Dict[str, float],
        val_prices: Dict[str, float],
        apply_drift_band: bool = True,
        reason: str = "REBAL",
    ) -> str:
        t_nav = self.tradable_nav(val_prices)
        if t_nav <= 0:
            return "NO_OP"

        held_set = {t for t in ALL_ETFS if self.tax.held_qty(t) > 0}
        target_set = {t for t, w in target_weights.items() if w > 1e-6}
        cash_weight = (self.free_cash + self.pending_t2_cash) / t_nav

        if apply_drift_band and held_set == target_set and len(target_set) > 0:
            drifts = [
                abs((self.tax.held_qty(t) * val_prices[t]) / t_nav - target_weights[t])
                for t in target_set
                if t in val_prices and not np.isnan(val_prices[t]) and val_prices[t] > 0
            ]
            if drifts and max(drifts) <= self.cfg.drift_band and cash_weight <= 0.05:
                return f"HOLD(drift {max(drifts)*100:.1f}%)"

        trades_before = self.trades_count
        deployable_nav = t_nav * (1.0 - self.cfg.cash_reserve_pct)
        current_rupees = {
            t: self.tax.held_qty(t) * val_prices.get(t, 0.0)
            for t in ALL_ETFS
            if not np.isnan(val_prices.get(t, np.nan))
        }

        # Audit Fix #1: Use ±5% kept-sleeve shield ONLY on partial ticker swaps (held_set != target_set).
        # On >10% same-basket drift rebalances, leave locked_kept empty so trimmed cash deploys 100%.
        locked_kept: set = set()
        if apply_drift_band and (held_set != target_set) and self.cfg.kept_sleeve_tolerance > 0.0:
            for t in (held_set & target_set):
                cur_w = current_rupees.get(t, 0.0) / t_nav
                if abs(cur_w - target_weights[t]) <= self.cfg.kept_sleeve_tolerance:
                    locked_kept.add(t)

        def build_desired(locked: set) -> Dict[str, float]:
            non_locked = [t for t in target_set if t not in locked]
            locked_val = sum(current_rupees.get(t, 0.0) for t in locked)
            rem_dep = max(0.0, deployable_nav - locked_val)
            rem_w = sum(target_weights[t] for t in non_locked)
            des: Dict[str, float] = {t: 0.0 for t in ALL_ETFS}
            for t in locked:
                des[t] = current_rupees.get(t, 0.0)
            for t in non_locked:
                if rem_w > 1e-9:
                    raw_alloc = rem_dep * (target_weights[t] / rem_w)
                    cap_alloc = deployable_nav * min(1.0, target_weights[t] + self.cfg.kept_sleeve_tolerance)
                    des[t] = min(raw_alloc, cap_alloc) if locked else raw_alloc
                else:
                    des[t] = deployable_nav * target_weights[t]
            return des

        desired_rupees = build_desired(locked_kept)
        # Safety fallback: if caps would strand >4% cash idle, unlock all sleeves for clean deployment
        if locked_kept and sum(desired_rupees.values()) < deployable_nav * 0.96:
            locked_kept.clear()
            desired_rupees = build_desired(locked_kept)

        imm_pct = 1.0 if self.cfg.epi_100 else 0.80

        # Step 1: Sells on T+1
        for t in ALL_ETFS:
            if t in locked_kept:
                continue
            px = exec_prices.get(t, np.nan)
            if np.isnan(px) or px <= 0:
                continue
            held = self.tax.held_qty(t)
            if held == 0:
                continue
            if target_weights.get(t, 0.0) <= 1e-6:
                self.execute_sell(t, held, px, dt, immediate_cash_pct=imm_pct, reason=reason)
            elif current_rupees.get(t, 0.0) - desired_rupees[t] > px:
                sell_qty = int((current_rupees[t] - desired_rupees[t]) // px)
                if sell_qty > 0:
                    self.execute_sell(t, sell_qty, px, dt, immediate_cash_pct=imm_pct, reason=reason)

        # Step 2: Buys on T+1; queue 20% margin holdback for T+2
        buy_needs: Dict[str, float] = {}
        for t in ALL_ETFS:
            if t in locked_kept:
                continue
            px = exec_prices.get(t, np.nan)
            if np.isnan(px) or px <= 0:
                continue
            need = desired_rupees[t] - self.tax.held_qty(t) * px
            if need > px:
                buy_needs[t] = need

        total_need = sum(buy_needs.values())
        if total_need > 0:
            t2_remaining: Dict[str, float] = {}
            avail_today = max(0.0, self.free_cash)
            scale_today = min(1.0, avail_today / total_need)

            for t, need in buy_needs.items():
                spent = self.execute_buy(t, need * scale_today, exec_prices[t], dt, reason=reason)
                rem = need - spent
                if rem > exec_prices[t]:
                    t2_remaining[t] = rem

            if t2_remaining and self.pending_t2_cash > 10.0:
                self.pending_t2_buys = PendingBuyTranche(target_rupees=t2_remaining)

        return reason if self.trades_count > trades_before else "NO_TRADES"


# =============================================================================
# 5. TACTICAL ETF ROTATION v2.2.1 SIGNAL ENGINE
# =============================================================================

def select_equity_sleeves(
    eligible: List[Tuple[str, float, float]],
    k_slots: int,
    sim: PortfolioSimulator,
    cfg: StrategyConfig,
    exec_date: date,
    diag: Optional[Dict[str, Any]] = None,
) -> List[str]:
    if k_slots <= 0 or not eligible:
        return []

    selected: List[str] = [x[0] for x in eligible[:k_slots]]
    score_map = {t: sc for t, sc, _ in eligible}
    px_map = {t: px for t, _, px in eligible}

    hyst_kept: List[str] = []
    ltcg_kept: List[str] = []

    # Generic K-slot Hysteresis
    while True:
        incoming = sorted(
            [t for t in selected if sim.tax.held_qty(t) == 0],
            key=lambda t: score_map[t],
        )
        outgoing = sorted(
            [t for t, _, _ in eligible if t not in selected and sim.tax.held_qty(t) > 0],
            key=lambda t: score_map[t],
            reverse=True,
        )
        if not incoming or not outgoing:
            break
        inc_t, out_t = incoming[0], outgoing[0]
        if (score_map[inc_t] - score_map[out_t]) < cfg.hysteresis_gap:
            selected.remove(inc_t)
            selected.append(out_t)
            hyst_kept.append(SHORT_NAMES[out_t])
        else:
            break

    # Audit Fix #5: LTCG Hold Buffer strictly restricted to positive-momentum outgoing ETFs (Score > 0)
    incoming = sorted(
        [t for t in selected if sim.tax.held_qty(t) == 0],
        key=lambda t: score_map[t],
    )
    outgoing = sorted(
        [
            t for t, _, _ in eligible
            if t not in selected and sim.tax.held_qty(t) > 0 and score_map[t] > 0.0
        ],
        key=lambda t: score_map[t],
        reverse=True,
    )
    for out_t in outgoing:
        if not incoming:
            break
        total_qty = sim.tax.held_qty(out_t)
        if total_qty <= 0:
            continue
        qual_qty = 0
        qual_cost = 0.0
        for lot in sim.tax.lots[out_t]:
            age_days = (exec_date - lot.buy_date).days
            if (age_days >= cfg.ltcg_buffer_min_days) and (not is_long_term_holding(lot.buy_date, exec_date)):
                qual_qty += lot.qty
                qual_cost += lot.qty * lot.buy_price
        if qual_qty > 0 and qual_cost > 0:
            qual_share = qual_qty / total_qty
            qual_gain = ((px_map[out_t] * qual_qty) - qual_cost) / qual_cost
            if qual_share >= cfg.ltcg_buffer_min_weight and qual_gain > cfg.ltcg_buffer_min_gain:
                drop_t = incoming.pop(0)
                selected.remove(drop_t)
                selected.append(out_t)
                ltcg_kept.append(SHORT_NAMES[out_t])

    if diag is not None:
        diag["hyst_kept"] = hyst_kept
        diag["ltcg_kept"] = ltcg_kept

    return selected


def compute_v22_signals(
    close_df: pd.DataFrame,
    sig_idx: int,
    exec_date: date,
    sim: PortfolioSimulator,
    cfg: StrategyConfig,
    active_equity_etfs: List[str],
    diag_out: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, float]]:
    hist = close_df.iloc[: sig_idx + 1]
    min_req = max(cfg.long_lb, cfg.sma_window) + 1
    if len(hist) < min_req:
        return None

    if (
        "NIFTYBEES" not in hist.columns
        or "LIQUIDCASE" not in hist.columns
        or pd.isna(hist["NIFTYBEES"].iloc[-1])
        or pd.isna(hist["LIQUIDCASE"].iloc[-1])
    ):
        return None

    def score_etf(ticker: str) -> Optional[Tuple[float, float, float, float]]:
        if ticker not in hist.columns:
            return None
        pair = hist[[ticker, "LIQUIDCASE"]].dropna()
        if len(pair) < min_req:
            return None

        if pd.isna(hist[ticker].iloc[-1]):
            if sim.tax.held_qty(ticker) == 0:
                return None
            last_pos = hist.index.get_loc(pair.index[-1])
            if (len(hist) - 1) - last_pos > 3:
                return None

        s = pair[ticker]
        c = pair["LIQUIDCASE"]
        px = float(s.iloc[-1])
        sma200 = float(s.iloc[-cfg.sma_window:].mean())

        r_short = (px / float(s.iloc[-1 - cfg.short_lb])) - 1.0
        r_long = (px / float(s.iloc[-1 - cfg.long_lb])) - 1.0
        r_cash_short = (float(c.iloc[-1]) / float(c.iloc[-1 - cfg.short_lb])) - 1.0
        r_cash_long = (float(c.iloc[-1]) / float(c.iloc[-1 - cfg.long_lb])) - 1.0

        e_short = r_short - r_cash_short
        e_long = r_long - r_cash_long

        log_rets = np.log(s / s.shift(1)).dropna()
        vol_short = max(float(log_rets.iloc[-cfg.short_lb:].std(ddof=1) * np.sqrt(252.0)), cfg.vol_floor)
        vol_long = max(float(log_rets.iloc[-cfg.long_lb:].std(ddof=1) * np.sqrt(252.0)), cfg.vol_floor)

        # Audit Fix #2: Dynamic horizon annualization (unit-consistent across all Gate 4 lookbacks)
        sr_short = (e_short * (252.0 / cfg.short_lb)) / vol_short
        sr_long = (e_long * (252.0 / cfg.long_lb)) / vol_long
        score = 0.5 * sr_short + 0.5 * sr_long
        return score, e_short, px, sma200

    # 1) Macro Regime State Machine (Day-1 seeded, ±2% deadband)
    nifty_stats = score_etf("NIFTYBEES")
    if nifty_stats is None:
        return None
    _, _, nifty_px, nifty_sma = nifty_stats

    if sim.macro_state is None:
        sim.macro_state = "BULL" if nifty_px >= nifty_sma else "BEAR"
    elif nifty_px > (1.0 + cfg.macro_deadband) * nifty_sma:
        sim.macro_state = "BULL"
    elif nifty_px < (1.0 - cfg.macro_deadband) * nifty_sma:
        sim.macro_state = "BEAR"

    # 2) Regime-Aware Entry vs. Held Continuation Gate (Audit Fix #4)
    eligible: List[Tuple[str, float, float]] = []
    fail_reason: Dict[str, str] = {}
    score_summary: List[str] = []

    for t in active_equity_etfs:
        res = score_etf(t)
        if res is None:
            score_summary.append(f"{SHORT_NAMES[t]}:NA")
            fail_reason[t] = "NoData"
            continue
        score, e_short, px, sma200 = res
        is_held = sim.tax.held_qty(t) > 0

        if is_held and sim.macro_state == "BULL":
            sma_ok = px > (1.0 - cfg.held_sma_buffer) * sma200
            score_ok = score > cfg.held_score_exit_floor
            ok = sma_ok and score_ok
            if not ok:
                fail_reason[t] = "SMA200" if not sma_ok else "Score<=-0.25"
        elif is_held and sim.macro_state == "BEAR":
            # In BEAR markets, drop the -0.25 deadband so negative-momentum holds exit immediately
            sma_ok = px > sma200
            score_ok = score > 0.0
            ok = sma_ok and score_ok
            if not ok:
                fail_reason[t] = "BEAR_SMA200" if not sma_ok else "BEAR_Score<=0"
        else:
            sma_ok = px > sma200
            ok = (score > 0.0) and (e_short > 0.0) and sma_ok
            if not ok:
                fail_reason[t] = "SMA200" if not sma_ok else ("Score<=0" if score <= 0.0 else "E_short<=0")

        mark = "+" if (ok and is_held) else ("*" if ok else "")
        score_summary.append(f"{SHORT_NAMES[t]}:{score:+.2f}({e_short*100:+.0f}%){mark}")
        if ok:
            eligible.append((t, score, px))

    eligible.sort(key=lambda x: x[1], reverse=True)
    n_elig = len(eligible)

    # 3) Tiered Equity Allocation Cap
    half_eq = cfg.max_equity_weight / 2.0
    if sim.macro_state == "BULL" and n_elig >= 2:
        k_slots, eq_weight = 2, cfg.max_equity_weight
    elif (sim.macro_state == "BULL" and n_elig == 1) or (sim.macro_state == "BEAR" and n_elig >= 1):
        k_slots, eq_weight = 1, half_eq
    else:
        k_slots, eq_weight = 0, 0.0

    # 4) Equity Selection
    sel_diag: Dict[str, Any] = {}
    selected_eq = select_equity_sleeves(eligible, k_slots, sim, cfg, exec_date, diag=sel_diag)

    # 5) Assemble Final Portfolio Weights (Permanent 25% Gold + >=15% Liquid)
    weights: Dict[str, float] = {}
    if k_slots > 0 and selected_eq:
        per_slot = eq_weight / len(selected_eq)
        for t in selected_eq:
            weights[t] = per_slot

    weights["GOLDBEES"] = cfg.gold_floor
    rem_liquid = max(cfg.liquid_floor, 1.0 - sum(weights.values()))
    weights["LIQUIDCASE"] = rem_liquid

    if diag_out is not None:
        sig_date = close_df.index[sig_idx].date().isoformat()
        target_str = " ".join(f"{SHORT_NAMES[t]}:{int(round(w*100))}%" for t, w in weights.items())
        guard_notes = []
        if sel_diag.get("hyst_kept"):
            guard_notes.append(f"Hyst({','.join(sel_diag['hyst_kept'])})")
        if sel_diag.get("ltcg_kept"):
            guard_notes.append(f"LTCG({','.join(sel_diag['ltcg_kept'])})")

        elig_set = {t for t, _, _ in eligible}
        exit_causes: List[str] = []
        for t in active_equity_etfs:
            if sim.tax.held_qty(t) > 0 and t not in selected_eq:
                if t in fail_reason:
                    exit_causes.append(fail_reason[t])
                elif t in elig_set and sim.macro_state == "BEAR" and k_slots == 1:
                    exit_causes.append("Macro_BEAR")
                else:
                    exit_causes.append("Rank_Swap")

        diag_out.update({
            "SigDate": sig_date,
            "ExecDate": exec_date.isoformat(),
            "Macro": f"{sim.macro_state} ({(nifty_px/nifty_sma - 1.0)*100:+.1f}%)",
            "Elig": n_elig,
            "Scores": " ".join(score_summary),
            "Target": target_str,
            "Guards": ",".join(guard_notes) if guard_notes else "-",
            "ExitCauses": exit_causes,
        })

    return weights


# =============================================================================
# 6. SIMULATION RUNNERS & METRICS (QUARTERLY v2.2.1 + LTCG-AWARE BENCHMARKS)
# =============================================================================

def compute_metrics(
    name: str,
    curve: pd.Series,
    liq_close: pd.Series,
    sim: PortfolioSimulator,
    last_close: Dict[str, float],
) -> BacktestResult:
    start_val = sim.cfg.initial_capital
    end_val = float(curve.iloc[-1])
    days = (curve.index[-1] - curve.index[0]).days
    years = max(days / 365.25, 1e-6)

    cagr = (end_val / start_val) ** (1.0 / years) - 1.0

    exit_friction, inc_tax = sim.tax.estimate_terminal_liquidation_drag(
        curve.index[-1].date(), last_close
    )
    post_liq_val = max(1.0, end_val - exit_friction - inc_tax)
    post_liq_cagr = (post_liq_val / start_val) ** (1.0 / years) - 1.0

    full_series = pd.concat([pd.Series([start_val], index=[curve.index[0]]), curve])
    max_dd = float(((full_series / full_series.cummax()) - 1.0).min())
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    daily_ret = curve.pct_change().dropna()
    rf_series = liq_close.reindex(curve.index).pct_change().reindex(daily_ret.index).fillna(0.06 / 252.0)
    excess = daily_ret - rf_series
    std = float(excess.std(ddof=1))
    sharpe = float((excess.mean() / std) * np.sqrt(252.0)) if std > 1e-12 else 0.0

    avg_nav = float(curve.mean())
    ann_turnover = ((sim.total_traded_value / 2.0) / avg_nav / years) * 100.0 if avg_nav > 0 else 0.0

    return BacktestResult(
        name=name,
        equity_curve=curve,
        post_liq_terminal_value=post_liq_val,
        cagr=cagr,
        post_liq_cagr=post_liq_cagr,
        max_drawdown=max_dd,
        calmar=calmar,
        sharpe=sharpe,
        annual_turnover_pct=ann_turnover,
        total_charges=sim.total_charges,
        total_slippage=sim.total_slippage,
        total_tax_paid=sim.tax.total_tax_paid - sim.tax.total_tax_refunded,
        trades_count=sim.trades_count,
        signal_log=sim.signal_log,
        fill_log=sim.fill_log,
    )


def _should_static_rebalance(
    sim: PortfolioSimulator,
    target_weights: Dict[str, float],
    dt: date,
    last_rebal_dt: Optional[date],
    val_prices: Dict[str, float],
    cfg: StrategyConfig,
) -> bool:
    """Audit Fix #6: LTCG-safe annual static rebalance (>=370d gap & >3% max sleeve drift)."""
    if last_rebal_dt is None:
        return True
    if (dt - last_rebal_dt).days < cfg.static_rebal_min_days:
        return False
    t_nav = sim.tradable_nav(val_prices)
    if t_nav <= 0:
        return False
    drifts = [
        abs((sim.tax.held_qty(t) * val_prices.get(t, 0.0)) / t_nav - w)
        for t, w in target_weights.items()
        if w > 1e-6 and t in val_prices and not np.isnan(val_prices[t]) and val_prices[t] > 0
    ]
    return bool(drifts) and (max(drifts) > cfg.static_rebal_drift_band)


def run_backtest(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    cfg: StrategyConfig,
    mode: str = "tactical_v22",
    label: str = "Tactical v2.2.1",
    log_trades: bool = False,
) -> BacktestResult:
    sim = PortfolioSimulator(cfg, record_logs=log_trades)
    active_eq = EQUITY_ETFS if cfg.include_mom30 else [t for t in EQUITY_ETFS if t != "MOM30IETF"]

    dates = close_df.index
    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    sim_indices = np.where(mask)[0]
    if len(sim_indices) < 20:
        raise ValueError(f"Insufficient trading days in window {start_date}..{end_date}")

    # Audit Fix #3: Guard static_30_30_25_15 if MOM30IETF is unavailable at window start
    mom_avail_start = (
        cfg.include_mom30
        and "MOM30IETF" in close_df.columns
        and close_df["MOM30IETF"].iloc[: sim_indices[0] + 1].notna().any()
    )
    static_factor_etf = "MOM30IETF" if mom_avail_start else "JUNIORBEES"

    qtr_series = pd.Series(dates.to_period("Q"), index=dates)
    is_quarter_end = qtr_series != qtr_series.shift(-1)

    last_valid_close: Dict[str, float] = {}
    pre_idx = sim_indices[0]
    for t in ALL_ETFS:
        if t in close_df.columns:
            pre_s = close_df[t].iloc[:pre_idx].dropna()
            if not pre_s.empty:
                last_valid_close[t] = float(pre_s.iloc[-1])

    pending_weights: Optional[Dict[str, float]] = None
    pending_diag: Optional[Dict[str, Any]] = None
    initialized_bh = False
    last_static_rebal: Optional[date] = None
    nav_records: List[Tuple[pd.Timestamp, float]] = []

    for pos, idx in enumerate(sim_indices):
        ts = dates[idx]
        dt = ts.date()
        next_dt = dates[sim_indices[pos + 1]].date() if pos + 1 < len(sim_indices) else None
        next_next_dt = dates[sim_indices[pos + 2]].date() if pos + 2 < len(sim_indices) else None
        sim.dp_charged_today.clear()

        exec_px: Dict[str, float] = {}
        val_open_px: Dict[str, float] = {}
        for t in ALL_ETFS:
            o_val = float(open_df[t].iloc[idx]) if t in open_df.columns else np.nan
            if not np.isnan(o_val) and o_val > 0:
                exec_px[t] = o_val
                val_open_px[t] = o_val
            else:
                exec_px[t] = np.nan
                if t in last_valid_close:
                    val_open_px[t] = last_valid_close[t]

        # 1) Credit matured ITR refunds & unlock T+1/T+2 settlements
        sim.credit_matured_refunds(dt)
        sim.unlock_settlements_and_fill(dt, exec_px)

        # 2) Execute scheduled rebalance or benchmark entry
        if mode == "tactical_v22":
            if pos == 0:
                init_diag: Optional[Dict[str, Any]] = {} if log_trades else None
                init_w = compute_v22_signals(
                    close_df, max(0, idx - 1), dt, sim, cfg, active_eq, diag_out=init_diag
                )
                if init_w is None:
                    init_w = {"GOLDBEES": cfg.gold_floor, "LIQUIDCASE": 1.0 - cfg.gold_floor}
                    if log_trades and init_diag is not None:
                        init_diag.update({
                            "SigDate": dates[max(0, idx - 1)].date().isoformat(),
                            "ExecDate": dt.isoformat(),
                            "Macro": "FALLBACK_INIT",
                            "Elig": 0,
                            "Scores": "Benchmark/Cash NaN on Day-0 bar",
                            "Target": f"GLD:{int(cfg.gold_floor*100)}% LIQ:{int((1-cfg.gold_floor)*100)}%",
                            "Guards": "-",
                            "ExitCauses": [],
                        })
                act = sim.rebalance_to_weights(
                    init_w, dt, exec_px, val_open_px, apply_drift_band=False, reason="INIT"
                )
                if log_trades and init_diag:
                    init_diag["Action"] = act
                    sim.signal_log.append(init_diag)
            elif pending_weights is not None:
                act = sim.rebalance_to_weights(
                    pending_weights, dt, exec_px, val_open_px, apply_drift_band=True, reason="REBAL"
                )
                if log_trades and pending_diag is not None:
                    pending_diag["Action"] = act
                    sim.signal_log.append(pending_diag)
                pending_weights = None
                pending_diag = None

        elif mode == "bh_nifty" and not initialized_bh:
            if not np.isnan(exec_px.get("NIFTYBEES", np.nan)):
                sim.rebalance_to_weights({"NIFTYBEES": 1.0}, dt, exec_px, val_open_px, apply_drift_band=False)
                initialized_bh = True

        elif mode == "bh_mom30" and not initialized_bh:
            if not np.isnan(exec_px.get("MOM30IETF", np.nan)):
                sim.rebalance_to_weights({"MOM30IETF": 1.0}, dt, exec_px, val_open_px, apply_drift_band=False)
                initialized_bh = True

        elif mode == "static_60_20_20":
            w_st = {"NIFTYBEES": 0.60, "GOLDBEES": 0.20, "LIQUIDCASE": 0.20}
            if _should_static_rebalance(sim, w_st, dt, last_static_rebal, val_open_px, cfg):
                sim.rebalance_to_weights(w_st, dt, exec_px, val_open_px, apply_drift_band=False)
                last_static_rebal = dt

        elif mode == "static_30_30_25_15":
            w_sf = {"NIFTYBEES": 0.30, static_factor_etf: 0.30, "GOLDBEES": 0.25, "LIQUIDCASE": 0.15}
            if _should_static_rebalance(sim, w_sf, dt, last_static_rebal, val_open_px, cfg):
                sim.rebalance_to_weights(w_sf, dt, exec_px, val_open_px, apply_drift_band=False)
                last_static_rebal = dt

        # 3) T-1 Advance Tax & FY-End pre-funding + statutory settlements
        sim.handle_tax_events(dt, next_dt, next_next_dt, exec_px)

        # 4) Mark-to-market daily NAV
        for t in ALL_ETFS:
            c_val = float(close_df[t].iloc[idx]) if t in close_df.columns else np.nan
            if not np.isnan(c_val) and c_val > 0:
                last_valid_close[t] = c_val
        nav_records.append((ts, sim.total_nav(last_valid_close)))

        # 5) Quarter-end signal evaluation (strictly after close -> executes T+1)
        if mode == "tactical_v22" and bool(is_quarter_end.iloc[idx]) and next_dt is not None:
            diag_buf: Optional[Dict[str, Any]] = {} if log_trades else None
            pending_weights = compute_v22_signals(
                close_df, idx, next_dt, sim, cfg, active_eq, diag_out=diag_buf
            )
            if pending_weights is not None:
                pending_diag = diag_buf
            elif log_trades:
                sim.signal_log.append({
                    "SigDate": dt.isoformat(),
                    "ExecDate": next_dt.isoformat(),
                    "Macro": "MISSING_BAR",
                    "Elig": 0,
                    "Scores": "Benchmark/Cash NaN",
                    "Target": "HOLD",
                    "Guards": "-",
                    "ExitCauses": [],
                    "Action": "HOLD_GLITCH",
                })

    curve = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
        name=label,
    )
    return compute_metrics(label, curve, close_df["LIQUIDCASE"], sim, last_valid_close)


# =============================================================================
# 7. DATA LOADERS (PRE-BACKFILL RAW SPAN SNAPSHOT + NO FFILL)
# =============================================================================

def _apply_annual_td_drag(df: pd.DataFrame, ticker: str, cutoff_date: str) -> pd.DataFrame:
    td = TRI_PROXY_ANNUAL_TD.get(ticker, 0.0)
    if td <= 0:
        return df
    out = df.copy()
    mask = out.index < pd.Timestamp(cutoff_date)
    if mask.any():
        n_days = int(mask.sum())
        daily_drag = (1.0 - td) ** (1.0 / 252.0)
        factors = daily_drag ** np.arange(n_days)
        factors = factors / factors[-1]
        for col in ("Open", "Close"):
            out.loc[mask, col] = out.loc[mask, col].values * factors
    return out


def _snapshot_raw_spans(open_df: pd.DataFrame, close_df: pd.DataFrame) -> Dict[str, RawSpanInfo]:
    info: Dict[str, RawSpanInfo] = {}
    for t in ALL_ETFS:
        if t not in close_df.columns or close_df[t].dropna().empty:
            note = "100% synth 6.2% (CSV missing)" if t == "LIQUIDCASE" else "MISSING"
            info[t] = RawSpanInfo(t, None, None, 0, 0, 0, None, note)
            continue
        s_c = close_df[t].dropna()
        first_ts, last_ts = s_c.index[0], s_c.index[-1]
        in_span_c = close_df.loc[first_ts:last_ts, t]
        in_span_o = open_df.loc[first_ts:last_ts, t] if t in open_df.columns else pd.Series(dtype=float)
        miss_c = int(in_span_c.isna().sum())
        miss_o = int(in_span_o.isna().sum()) if not in_span_o.empty else len(in_span_c)
        min_drop = float(s_c.pct_change().min() * 100.0) if len(s_c) > 1 else 0.0
        note = "-"
        if t == "LIQUIDCASE" and first_ts > close_df.index[0]:
            note = f"Pre-{first_ts.date()} synth 6.2%"
        info[t] = RawSpanInfo(
            ticker=t,
            first_bar=first_ts.date().isoformat(),
            last_bar=last_ts.date().isoformat(),
            bars=len(s_c),
            missing_close=miss_c,
            missing_open=miss_o,
            worst_1d_drop_pct=min_drop,
            note=note,
        )
    return info


def _backfill_liquidcase_prelisting(open_df: pd.DataFrame, close_df: pd.DataFrame) -> None:
    idx = close_df.index
    daily_rf = (1.0 + 0.062) ** (1.0 / 252.0)
    if "LIQUIDCASE" in close_df.columns and close_df["LIQUIDCASE"].notna().any():
        first_valid = close_df["LIQUIDCASE"].first_valid_index()
        anchor = float(close_df.loc[first_valid, "LIQUIDCASE"])
        pre_mask = idx < first_valid
        n_pre = int(pre_mask.sum())
        if n_pre > 0:
            back_vals = anchor / (daily_rf ** np.arange(n_pre, 0, -1))
            close_df.loc[pre_mask, "LIQUIDCASE"] = back_vals
            open_df.loc[pre_mask, "LIQUIDCASE"] = back_vals
    else:
        vals = 100.0 * (daily_rf ** np.arange(len(idx)))
        close_df["LIQUIDCASE"] = vals
        open_df["LIQUIDCASE"] = vals


def load_from_csv_dir(
    data_dir: Path,
    apply_tri_td: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, RawSpanInfo]]:
    opens, closes = {}, {}
    for t in ALL_ETFS:
        fpath = data_dir / f"{t}.csv"
        if not fpath.exists():
            if t == "LIQUIDCASE":
                continue
            raise FileNotFoundError(f"Missing required CSV: {fpath}")
        raw = pd.read_csv(fpath)
        cols = {c.lower().strip(): c for c in raw.columns}
        dt_col = cols.get("date") or cols.get("timestamp")
        o_col = cols.get("open")
        c_col = cols.get("adj close") or cols.get("close")
        if not (dt_col and o_col and c_col):
            raise ValueError(f"{fpath} must contain Date, Open, Close columns.")
        df = pd.DataFrame({
            "Open": pd.to_numeric(raw[o_col], errors="coerce"),
            "Close": pd.to_numeric(raw[c_col], errors="coerce"),
        })
        df.index = pd.to_datetime(raw[dt_col]).dt.tz_localize(None)
        df = df.sort_index()[~df.index.duplicated(keep="last")]
        df = df[(df["Open"] > 0.0) & (df["Close"] > 0.0)].dropna()
        if apply_tri_td and t in ETF_LISTING_DATES:
            df = _apply_annual_td_drag(df, t, ETF_LISTING_DATES[t])
        opens[t] = df["Open"]
        closes[t] = df["Close"]

    open_df = pd.DataFrame(opens).sort_index()
    close_df = pd.DataFrame(closes).sort_index()
    raw_spans = _snapshot_raw_spans(open_df, close_df)
    _backfill_liquidcase_prelisting(open_df, close_df)
    return open_df, close_df, raw_spans


def load_from_yfinance(
    start: str = "2014-01-01",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, RawSpanInfo]]:
    import yfinance as yf

    opens, closes = {}, {}
    for t in ALL_ETFS:
        df = yf.download(f"{t}.NS", start=start, auto_adjust=True, progress=False)
        if df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[(df["Open"] > 0.0) & (df["Close"] > 0.0)].dropna(subset=["Open", "Close"])
        opens[t] = df["Open"]
        closes[t] = df["Close"]

    open_df = pd.DataFrame(opens).sort_index()
    close_df = pd.DataFrame(closes).sort_index()
    raw_spans = _snapshot_raw_spans(open_df, close_df)
    _backfill_liquidcase_prelisting(open_df, close_df)
    return open_df, close_df, raw_spans


def generate_synthetic_demo(
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, RawSpanInfo]]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", "2026-12-11")
    n = len(dates)

    mkt = rng.normal(0.11 / 252.0, 0.14 / np.sqrt(252.0), size=n)
    chop_mask = (dates >= "2018-02-01") & (dates <= "2019-08-31")
    mkt[chop_mask] = rng.normal(0.01 / 252.0, 0.16 / np.sqrt(252.0), size=int(chop_mask.sum()))
    crash_mask = (dates >= "2020-02-20") & (dates <= "2020-03-24")
    mkt[crash_mask] = rng.normal(-0.018, 0.032, size=int(crash_mask.sum()))
    bear_2022 = (dates >= "2021-10-15") & (dates <= "2022-06-20")
    mkt[bear_2022] = rng.normal(-0.18 / 252.0, 0.19 / np.sqrt(252.0), size=int(bear_2022.sum()))

    specs = {
        "NIFTYBEES":  (1.00, 0.00, 0.04, 100.0),
        "JUNIORBEES": (1.18, 0.02, 0.09, 200.0),
        "MID150BEES": (1.22, 0.04, 0.11, 80.0),
        "MOM30IETF":  (1.15, 0.06, 0.12, 25.0),
        "GOLDBEES":   (-0.12, 0.095, 0.12, 40.0),
    }

    closes, opens = {}, {}
    for t, (beta, alpha, idio_vol, p0) in specs.items():
        idio = rng.normal(alpha / 252.0, idio_vol / np.sqrt(252.0), size=n)
        rets = beta * mkt + idio
        c = p0 * np.exp(np.cumsum(rets))
        gap = rng.normal(0.0, 0.0025, size=n)
        o = np.r_[p0, c[:-1] * (1.0 + gap[1:])]
        closes[t] = c
        opens[t] = o

    liq_c = 100.0 * ((1.0 + 0.062) ** (np.arange(n) / 252.0))
    closes["LIQUIDCASE"] = liq_c
    opens["LIQUIDCASE"] = liq_c
    open_df, close_df = pd.DataFrame(opens, index=dates), pd.DataFrame(closes, index=dates)
    raw_spans = _snapshot_raw_spans(open_df, close_df)
    return open_df, close_df, raw_spans


# =============================================================================
# 8. BUILT-IN UNIT TEST SUITE (--self-test: 11 TESTS)
# =============================================================================

def run_self_tests() -> None:
    print("Running v2.2.1 accounting, tax, settlement, and signal unit tests...")
    cfg = StrategyConfig(initial_capital=500_000.0, tax_regime="flat_30")
    px_dummy = {"NIFTYBEES": 100.0, "GOLDBEES": 50.0, "LIQUIDCASE": 100.0}

    # Test 1: March 30 T-1 pre-funding & March 31 convergent tax settlement
    sim = PortfolioSimulator(cfg)
    sim.free_cash = 0.0
    sim.tax.reset_for_new_fy(2026)
    sim.tax.add_lot("NIFTYBEES", date(2025, 6, 1), 1000, 100.0, 0.0)
    sim.tax.fy_gains["eq_stcg"] = 100_000.0
    for cutoff, _ in advance_tax_schedule_for_fy(2026):
        sim.paid_cutoffs.add((2026, cutoff))
        sim.prefunded_cutoffs.add((2026, cutoff))
    sim.handle_tax_events(
        dt=date(2026, 3, 30),
        next_dt=date(2026, 3, 31),
        next_next_dt=date(2026, 4, 1),
        exec_prices={"NIFTYBEES": 200.0, "GOLDBEES": 50.0, "LIQUIDCASE": 100.0},
    )
    assert sim.pending_t1_tax_cash > 22_000.0
    assert sim.total_nav({"NIFTYBEES": 200.0}) > sim.tradable_nav({"NIFTYBEES": 200.0})
    trades_before_mar31 = sim.trades_count
    sim.unlock_settlements_and_fill(date(2026, 3, 31), {"NIFTYBEES": 200.0})
    sim.handle_tax_events(
        dt=date(2026, 3, 31),
        next_dt=date(2026, 4, 1),
        next_next_dt=date(2026, 4, 2),
        exec_prices={"NIFTYBEES": 200.0, "GOLDBEES": 50.0, "LIQUIDCASE": 100.0},
    )
    assert sim.trades_count == trades_before_mar31
    assert sim.tax.total_tax_paid > 22_500.0 and sim.tax.fy_gains["eq_stcg"] == 0.0
    print("  [PASS] Test 1: March 30 T-1 pre-funding & March 31 convergent tax")

    # Test 2: Statutory 15% / 45% / 75% / 100% quarterly Advance Tax
    sim2 = PortfolioSimulator(cfg)
    sim2.free_cash = 50_000.0
    sim2.tax.reset_for_new_fy(2026)
    sim2.tax.fy_gains["eq_stcg"] = 100_000.0
    for dt_c, expected_cum in [
        (date(2025, 6, 15), 3_120.0),
        (date(2025, 9, 15), 9_360.0),
        (date(2025, 12, 15), 15_600.0),
        (date(2026, 3, 15), 20_800.0),
    ]:
        sim2.handle_tax_events(dt_c, date(dt_c.year, dt_c.month, dt_c.day + 1), None, px_dummy)
        assert abs(sim2.tax.tax_paid_this_fy - expected_cum) < 1e-2
    print("  [PASS] Test 2: Statutory 15%/45%/75%/100% quarterly Advance Tax")

    # Test 3: Leap-day + 365-day quarterly anniversary trap + 25% anti-dust guard
    assert not is_long_term_holding(date(2024, 2, 29), date(2025, 2, 28))
    assert is_long_term_holding(date(2024, 2, 29), date(2025, 3, 1))
    assert not is_long_term_holding(date(2024, 4, 1), date(2025, 4, 1))
    elig = [("MOM30IETF", 2.00, 30.0), ("JUNIORBEES", 1.80, 700.0), ("MID150BEES", 1.00, 120.0)]

    sim3 = PortfolioSimulator(cfg)
    sim3.tax.add_lot("MID150BEES", date(2024, 4, 1), 1, 100.0, 0.0)
    sim3.tax.add_lot("MID150BEES", date(2025, 1, 2), 999, 118.0, 0.0)
    assert "MID150BEES" not in select_equity_sleeves(elig, 2, sim3, cfg, exec_date=date(2025, 4, 1))

    sim4 = PortfolioSimulator(cfg)
    sim4.tax.add_lot("MID150BEES", date(2024, 4, 1), 300, 100.0, 0.0)
    sim4.tax.add_lot("MID150BEES", date(2025, 1, 2), 700, 118.0, 0.0)
    assert "MID150BEES" in select_equity_sleeves(elig, 2, sim4, cfg, exec_date=date(2025, 4, 1))
    print("  [PASS] Test 3: Leap-day, 365d quarterly anniversary trap & 25% anti-dust guard")

    # Test 4: Tier-1 incoming-vs-outgoing hysteresis
    sim5 = PortfolioSimulator(cfg)
    sim5.tax.add_lot("JUNIORBEES", date(2025, 1, 1), 10, 700.0, 0.0)
    sim5.tax.add_lot("MID150BEES", date(2025, 1, 1), 10, 200.0, 0.0)
    elig_h = [("MOM30IETF", 1.20, 30.0), ("JUNIORBEES", 1.10, 700.0), ("MID150BEES", 1.05, 200.0)]
    assert set(select_equity_sleeves(elig_h, 2, sim5, cfg, exec_date=date(2025, 7, 1))) == {"JUNIORBEES", "MID150BEES"}
    print("  [PASS] Test 4: Tier-1 incoming-vs-outgoing hysteresis")

    # Test 5: 8-year loss expiry & FY 2026-27 New Regime slab + 87A + marginal relief
    cfg_nr = StrategyConfig(tax_regime="new_regime_zero_other")
    t_eng = FIFOTaxEngine(cfg=cfg_nr)
    t_eng.cf_stcl.append((2017, 50_000.0))
    t_eng.cf_stcl.append((2018, 25_000.0))
    t_eng.reset_for_new_fy(2026)
    assert len(t_eng.cf_stcl) == 1 and t_eng.cf_stcl[0] == (2018, 25_000.0)
    t_eng.fy_gains["gold_stcg"] = 300_000.0
    t_eng.fy_gains["eq_stcg"] = 125_000.0
    assert t_eng.compute_fy_tax(commit=False) == 0.0
    t_eng_mr = FIFOTaxEngine(cfg=cfg_nr)
    t_eng_mr.fy_gains["liq_stcg"] = 1_210_000.0
    assert abs(t_eng_mr.compute_fy_tax(commit=False) - 10_400.0) < 1e-2
    t_eng2 = FIFOTaxEngine(cfg=cfg_nr)
    t_eng2.fy_gains["liq_stcg"] = 1_500_000.0
    assert abs(t_eng2.compute_fy_tax(commit=False) - 109_200.0) < 1e-2
    print("  [PASS] Test 5: 8-year expiry & FY 2026-27 New Regime slab + marginal relief")

    # Test 6: Missing Open price on rebalance day protects NAV & other sleeve
    sim6 = PortfolioSimulator(cfg)
    sim6.free_cash = 0.0
    sim6.tax.add_lot("NIFTYBEES", date(2025, 1, 1), 1000, 100.0, 0.0)
    sim6.tax.add_lot("JUNIORBEES", date(2025, 1, 1), 1000, 100.0, 0.0)
    sim6.rebalance_to_weights(
        {"NIFTYBEES": 0.50, "JUNIORBEES": 0.50},
        dt=date(2025, 4, 1),
        exec_prices={"NIFTYBEES": 100.0, "JUNIORBEES": np.nan},
        val_prices={"NIFTYBEES": 100.0, "JUNIORBEES": 100.0},
        apply_drift_band=True,
    )
    assert sim6.tax.held_qty("NIFTYBEES") == 1000
    print("  [PASS] Test 6: NaN Open price valuation isolation")

    # Test 7: Missing quarter-end NIFTYBEES bar returns None (holds portfolio)
    _, synth_c, _ = generate_synthetic_demo(seed=7)
    synth_c_glitch = synth_c.copy()
    synth_c_glitch.loc[synth_c_glitch.index[300], "NIFTYBEES"] = np.nan
    assert compute_v22_signals(
        synth_c_glitch, 300, synth_c_glitch.index[301].date(), PortfolioSimulator(cfg), cfg, EQUITY_ETFS
    ) is None
    print("  [PASS] Test 7: Missing quarter-end benchmark holds portfolio")

    # Test 8: Permanent 25% Gold stays untouched at 27% during a partial equity swap
    sim8 = PortfolioSimulator(cfg)
    sim8.free_cash = 0.0
    sim8.tax.add_lot("NIFTYBEES", date(2025, 1, 1), 1500, 100.0, 0.0)
    sim8.tax.add_lot("JUNIORBEES", date(2025, 1, 1), 1400, 100.0, 0.0)
    sim8.tax.add_lot("GOLDBEES", date(2025, 1, 1), 1350, 100.0, 0.0)
    sim8.tax.add_lot("LIQUIDCASE", date(2025, 1, 1), 750, 100.0, 0.0)
    px8 = {t: 100.0 for t in ALL_ETFS}
    sim8.rebalance_to_weights(
        {"NIFTYBEES": 0.30, "MID150BEES": 0.30, "GOLDBEES": 0.25, "LIQUIDCASE": 0.15},
        dt=date(2025, 4, 1),
        exec_prices=px8,
        val_prices=px8,
        apply_drift_band=True,
    )
    assert sim8.tax.held_qty("GOLDBEES") == 1350
    assert sim8.tax.held_qty("LIQUIDCASE") == 750
    assert sim8.tax.held_qty("JUNIORBEES") == 0 and sim8.tax.held_qty("MID150BEES") > 1000
    print("  [PASS] Test 8: Permanent Gold & Liquid ±5% partial-swap shield")

    # Test 9: BULL-regime asymmetric Entry vs. Held Deadband & Permanent 25% Gold Core
    dates_t9 = pd.bdate_range("2024-01-01", periods=300)
    liq_t9 = 100.0 * ((1.0 + 0.062) ** (np.arange(300) / 252.0))
    nif_t9 = 100.0 * ((1.0 + 0.20) ** (np.arange(300) / 252.0))
    jun_t9 = np.concatenate([np.linspace(100.0, 118.0, 170), np.linspace(118.0, 119.0, 130)])
    df_t9 = pd.DataFrame({
        "NIFTYBEES": nif_t9,
        "JUNIORBEES": jun_t9,
        "GOLDBEES": 100.0 * np.ones(300),
        "LIQUIDCASE": liq_t9,
    }, index=dates_t9)

    w_unheld = compute_v22_signals(df_t9, 299, date(2025, 3, 1), PortfolioSimulator(cfg), cfg, ["NIFTYBEES", "JUNIORBEES"])
    assert w_unheld is not None and "JUNIORBEES" not in w_unheld
    assert abs(w_unheld["GOLDBEES"] - 0.25) < 1e-6 and abs(w_unheld["LIQUIDCASE"] - 0.45) < 1e-6

    sim9_held = PortfolioSimulator(cfg)
    sim9_held.tax.add_lot("JUNIORBEES", date(2024, 6, 1), 100, 105.0, 0.0)
    w_held = compute_v22_signals(df_t9, 299, date(2025, 3, 1), sim9_held, cfg, ["NIFTYBEES", "JUNIORBEES"])
    assert w_held is not None and "JUNIORBEES" in w_held and abs(w_held["LIQUIDCASE"] - 0.15) < 1e-6
    print("  [PASS] Test 9: BULL asymmetric Entry vs. Held Deadband & Permanent Gold")

    # Test 10: Audit Fix #1 — >10% same-basket drift rebalance deploys 100% of trimmed cash (zero stranding)
    sim10 = PortfolioSimulator(StrategyConfig(initial_capital=500_000.0, epi_100=True))
    sim10.free_cash = 0.0
    # Gold rallied to 36% (breaches 25% + 10% drift band); NIF=27%, JUN=26%, LIQ=11%
    sim10.tax.add_lot("NIFTYBEES", date(2025, 1, 1), 1350, 100.0, 0.0)
    sim10.tax.add_lot("JUNIORBEES", date(2025, 1, 1), 1300, 100.0, 0.0)
    sim10.tax.add_lot("GOLDBEES", date(2025, 1, 1), 1800, 100.0, 0.0)
    sim10.tax.add_lot("LIQUIDCASE", date(2025, 1, 1), 550, 100.0, 0.0)
    sim10.rebalance_to_weights(
        {"NIFTYBEES": 0.30, "JUNIORBEES": 0.30, "GOLDBEES": 0.25, "LIQUIDCASE": 0.15},
        dt=date(2025, 4, 1),
        exec_prices=px8,
        val_prices=px8,
        apply_drift_band=True,
    )
    assert sim10.free_cash < 5_000.0, f"Stranded cash after >10% drift rebalance: {sim10.free_cash}"
    assert sim10.tax.held_qty("NIFTYBEES") > 1450 and sim10.tax.held_qty("LIQUIDCASE") > 700
    print("  [PASS] Test 10: >10% same-basket drift rebalance deploys all cash")

    # Test 11: Audit Fixes #2, #4, #5 & #8 — Dynamic annualization, BEAR tightening, LTCG>0, Config sum
    try:
        StrategyConfig(max_equity_weight=0.70, gold_floor=0.25, liquid_floor=0.15)
        raise AssertionError("Config accepted weights summing to 1.10")
    except ValueError:
        pass

    # BEAR tightening: NIFTYBEES in BEAR (<SMA200), held JUNIORBEES has Score ~ -0.15 -> MUST EXIT
    nif_bear = np.concatenate([np.linspace(120.0, 120.0, 200), np.linspace(120.0, 95.0, 100)])
    jun_neg = np.concatenate([np.linspace(100.0, 103.0, 170), np.linspace(103.0, 102.5, 130)])
    df_bear = pd.DataFrame({
        "NIFTYBEES": nif_bear,
        "JUNIORBEES": jun_neg,
        "GOLDBEES": 100.0 * np.ones(300),
        "LIQUIDCASE": liq_t9,
    }, index=dates_t9)
    sim11 = PortfolioSimulator(cfg)
    sim11.tax.add_lot("JUNIORBEES", date(2024, 6, 1), 100, 100.0, 0.0)
    w_bear = compute_v22_signals(df_bear, 299, date(2025, 3, 1), sim11, cfg, ["NIFTYBEES", "JUNIORBEES"])
    assert w_bear is not None and "JUNIORBEES" not in w_bear and abs(w_bear["LIQUIDCASE"] - 0.75) < 1e-6

    # LTCG buffer MUST refuse negative-scoring outgoing ETF
    sim11_ltcg = PortfolioSimulator(cfg)
    sim11_ltcg.tax.add_lot("MID150BEES", date(2024, 4, 1), 500, 100.0, 0.0)
    elig_neg = [("MOM30IETF", 1.80, 30.0), ("JUNIORBEES", 1.50, 700.0), ("MID150BEES", -0.15, 120.0)]
    sel_neg = select_equity_sleeves(elig_neg, 2, sim11_ltcg, cfg, exec_date=date(2025, 4, 1))
    assert "MID150BEES" not in sel_neg, "LTCG buffer locked in a negative-scoring ETF!"

    # Dynamic annualization check: (63/126) and (126/252) produce nearly identical scores on steady drift
    cfg_short = StrategyConfig(short_lb=63, long_lb=126)
    diag_s, diag_l = {}, {}
    compute_v22_signals(df_t9, 299, date(2025, 3, 1), PortfolioSimulator(cfg_short), cfg_short, ["NIFTYBEES"], diag_s)
    compute_v22_signals(df_t9, 299, date(2025, 3, 1), PortfolioSimulator(cfg), cfg, ["NIFTYBEES"], diag_l)
    sc_s = float(diag_s["Scores"].split(":")[1].split("(")[0])
    sc_l = float(diag_l["Scores"].split(":")[1].split("(")[0])
    assert abs(sc_s - sc_l) < 0.15, f"Dynamic annualization mismatch: 63/126={sc_s} vs 126/252={sc_l}"
    print("  [PASS] Test 11: Dynamic annualization, BEAR tightening, LTCG>0 & Config check")
    print("All 11 unit tests PASSED.\n")


# =============================================================================
# 9. DIAGNOSTICS, ROLLUPS, REPORTING & PLATEAU SWEEP
# =============================================================================

def format_data_span_markdown(close_df: pd.DataFrame, raw_spans: Dict[str, RawSpanInfo]) -> str:
    lines = [
        "### Data-Span & Warmup Diagnostics (Pre-Backfill Raw CSVs)",
        "",
        "| Ticker | Raw First | Raw Last | Bars | Miss Close | Miss Open | 253-Bar Ready | Worst 1d Drop | Note |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :--- |",
    ]
    for t in ALL_ETFS:
        sp = raw_spans.get(t)
        if sp is None or sp.bars == 0:
            note = sp.note if sp else "MISSING"
            lines.append(f"| `{t}` | MISSING | MISSING | 0 | - | - | N/A | - | {note} |")
            continue
        pair_idx = close_df[[t, "LIQUIDCASE"]].dropna().index if t in close_df.columns else pd.DatetimeIndex([])
        ready_str = pair_idx[253].date().isoformat() if len(pair_idx) > 253 else "N/A (<254)"
        drop_str = f"{sp.worst_1d_drop_pct:.1f}%" if sp.worst_1d_drop_pct is not None else "-"
        lines.append(
            f"| `{t}` | `{sp.first_bar}` | `{sp.last_bar}` | {sp.bars} | "
            f"{sp.missing_close} | {sp.missing_open} | `{ready_str}` | {drop_str} | {sp.note} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_trade_log_markdown(
    period_name: str,
    res: BacktestResult,
    max_fill_rows_md: int = 120,
) -> str:
    lines = [
        f"#### Turnover & Signal Diagnostics Rollup — {period_name} ({res.name})",
        "",
        "| Fill Event | Count | Traded Value (₹) | Charges (₹) | Slippage (₹) | Realized P&L (₹) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_event: Dict[str, Dict[str, float]] = {}
    for f in res.fill_log:
        ev = f["Event"]
        rec = by_event.setdefault(ev, {"n": 0, "val": 0.0, "ch": 0.0, "sl": 0.0, "pnl": 0.0})
        rec["n"] += 1
        rec["val"] += float(f["Value"])
        rec["ch"] += float(f["Charges"])
        rec["sl"] += float(f["Slippage"])
        rec["pnl"] += float(f["RealizedPnL"])
    for ev in ("INIT", "REBAL", "T+2_FILL", "TAX_SELL"):
        if ev in by_event:
            r = by_event[ev]
            lines.append(
                f"| `{ev}` | {int(r['n'])} | {r['val']:,.0f} | {r['ch']:,.1f} | {r['sl']:,.1f} | {r['pnl']:+,.0f} |"
            )

    n_qtrs = len(res.signal_log)
    n_hold = sum(1 for row in res.signal_log if str(row.get("Action", "")).startswith("HOLD"))
    n_rebal = sum(1 for row in res.signal_log if row.get("Action") == "REBAL")
    n_hyst = sum(1 for row in res.signal_log if "Hyst(" in str(row.get("Guards", "")))
    n_ltcg = sum(1 for row in res.signal_log if "LTCG(" in str(row.get("Guards", "")))
    cause_ctr: Counter = Counter()
    for row in res.signal_log:
        for c in row.get("ExitCauses", []):
            cause_ctr[c] += 1
    cause_str = ", ".join(f"{k}: {v}" for k, v in cause_ctr.most_common()) if cause_ctr else "None"

    lines.extend([
        "",
        f"- **Quarterly Reviews:** {n_qtrs} | **Drift-Band HOLDs:** {n_hold} | **Executed REBALs:** {n_rebal} | "
        f"**Hysteresis Saves:** {n_hyst} | **LTCG Buffer Saves:** {n_ltcg}",
        f"- **Equity Exit Causes:** `{cause_str}`",
        "",
        f"#### Quarterly Signal Audit — {period_name}",
        "",
        "`*` = new entry eligible, `+` = held continuation (`BULL: Score>-0.25 & >0.98*SMA200`; `BEAR: Score>0 & >SMA200`).",
        "",
        "| Sig Date | Exec Date | Macro (NIF vs 200DMA) | Scores (`Score(E_short)`) | Target | Guards | Exit Cause | Action |",
        "| :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |",
    ])
    for row in res.signal_log:
        causes = ",".join(row.get("ExitCauses", [])) or "-"
        lines.append(
            f"| `{row['SigDate']}` | `{row['ExecDate']}` | {row['Macro']} | "
            f"`{row['Scores']}` | `{row['Target']}` | {row['Guards']} | `{causes}` | `{row['Action']}` |"
        )

    lines.extend([
        "",
        f"#### Executed Fills Ledger — {period_name} ({len(res.fill_log)} total fills)",
        "",
        "| Date | Event | Side | Ticker | Qty | Exec Px | Value (₹) | Charges (₹) | Slip (₹) | Realized P&L (₹) |",
        "| :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f in res.fill_log[:max_fill_rows_md]:
        pnl_str = f"{f['RealizedPnL']:+,.0f}" if f["Side"] == "SELL" else "-"
        lines.append(
            f"| `{f['Date']}` | `{f['Event']}` | {f['Side']} | `{f['Ticker']}` | {f['Qty']} | "
            f"{f['ExecPx']:.2f} | {f['Value']:,.0f} | {f['Charges']:.1f} | {f['Slippage']:.1f} | {pnl_str} |"
        )
    if len(res.fill_log) > max_fill_rows_md:
        lines.append(
            f"\n> Showing first {max_fill_rows_md} of {len(res.fill_log)} fills in Markdown. "
            "Full CSV saved in workflow artifact."
        )
    lines.append("")
    return "\n".join(lines)


def describe_equity_coverage(
    close_df: pd.DataFrame,
    active_eq: List[str],
    eff_start_ts: pd.Timestamp,
    eff_end_ts: pd.Timestamp,
    min_req: int = 253,
) -> str:
    at_start, mid_added = [], []
    for t in active_eq:
        if t not in close_df.columns or "LIQUIDCASE" not in close_df.columns:
            continue
        valid_idx = close_df[[t, "LIQUIDCASE"]].dropna().index
        if len(valid_idx) <= min_req:
            continue
        ready_ts = valid_idx[min_req]
        if ready_ts <= eff_start_ts:
            at_start.append(t)
        elif ready_ts <= eff_end_ts:
            mid_added.append(f"{t} (usable from {ready_ts.date()})")
    msg = f"- **Active Equity ETFs at Start:** `{', '.join(at_start) if at_start else 'None'}`"
    if mid_added:
        msg += f" | **Mid-Period Additions:** `{', '.join(mid_added)}`"
    return msg


def format_period_markdown(
    period_name: str,
    coverage_line: str,
    notes: List[str],
    results: List[BacktestResult],
    gate_lines: List[str],
) -> str:
    lines = [f"### {period_name}", "", coverage_line]
    for n in notes:
        lines.append(n)
    lines.extend([
        "",
        "| Strategy | Net CAGR | Post-Liq CAGR | Max DD | Calmar | Sharpe | Turn % | Costs (₹) | Net Tax (₹) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in results:
        lines.append(
            f"| {r.name} | {r.cagr*100:.2f}% | {r.post_liq_cagr*100:.2f}% | "
            f"{r.max_drawdown*100:.2f}% | {r.calmar:.2f} | {r.sharpe:.2f} | "
            f"{r.annual_turnover_pct:.1f}% | {r.total_charges + r.total_slippage:,.0f} | "
            f"{r.total_tax_paid:,.0f} |"
        )
    lines.append("")
    lines.extend(gate_lines)
    lines.append("")
    return "\n".join(lines)


def evaluate_gates(res_map: Dict[str, BacktestResult], static_factor_label: str) -> List[str]:
    t30 = res_map["Tactical v2.2.1 (30% Slab)"]
    t0 = res_map["Tactical v2.2.1 (NewRegime 0)"]
    nifty = res_map["NIFTYBEES Buy & Hold"]
    st30 = res_map["Static 60/20/20 (30% Slab)"]
    st0 = res_map["Static 60/20/20 (NewRegime 0)"]
    sf30 = res_map[f"{static_factor_label} (30% Slab)"]
    sf0 = res_map[f"{static_factor_label} (NewRegime 0)"]
    mom = res_map.get("MOM30IETF Buy & Hold")

    g1 = t30.calmar > nifty.calmar and (mom is None or t30.calmar > mom.calmar)
    g2 = abs(t30.max_drawdown) <= 0.70 * abs(nifty.max_drawdown)
    g3a = (t30.post_liq_cagr > st30.post_liq_cagr) and (t0.post_liq_cagr > st0.post_liq_cagr)
    g3b = (
        (t30.post_liq_cagr > sf30.post_liq_cagr)
        and (t0.post_liq_cagr > sf0.post_liq_cagr)
        and (t30.calmar >= sf30.calmar)
    )

    return [
        f"- **Gate 1 (`{'PASS' if g1 else 'FAIL'}`):** Net Calmar ({t30.calmar:.2f}) > NIFTYBEES ({nifty.calmar:.2f})"
        + (f" & MOM30IETF ({mom.calmar:.2f})" if mom else ""),
        f"- **Gate 2 (`{'PASS' if g2 else 'FAIL'}`):** MaxDD ({t30.max_drawdown*100:.1f}%) ≥ 30% lower than NIFTYBEES ({nifty.max_drawdown*100:.1f}%)",
        f"- **Gate 3A (`{'PASS' if g3a else 'FAIL'}`):** Post-Liq CAGR beats Static 60/20/20 "
        f"[30%: {t30.post_liq_cagr*100:.2f}% vs {st30.post_liq_cagr*100:.2f}% (Calmar {t30.calmar:.2f} vs {st30.calmar:.2f}) | "
        f"NR0: {t0.post_liq_cagr*100:.2f}% vs {st0.post_liq_cagr*100:.2f}%]",
        f"- **Gate 3B (`{'PASS' if g3b else 'FAIL'}`):** Beats matched {static_factor_label} "
        f"[30%: {t30.post_liq_cagr*100:.2f}% vs {sf30.post_liq_cagr*100:.2f}% (Calmar {t30.calmar:.2f} vs {sf30.calmar:.2f}) | "
        f"NR0: {t0.post_liq_cagr*100:.2f}% vs {sf0.post_liq_cagr*100:.2f}%]",
    ]


def run_plateau_sweep(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    period_name: str,
    start: str,
    end: str,
    base_cfg: StrategyConfig,
) -> str:
    lines = [
        f"### Gate 4 — Plateau Stability: {period_name} ({start} → {end}, 30% Slab)",
        "",
        "| SMA | Lookbacks | Net CAGR | Post-Liq CAGR | Max DD | Calmar |",
        "| ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    calmars = []
    for sma in (150, 200, 250):
        for short_lb, long_lb in ((63, 126), (126, 252), (189, 252)):
            c = StrategyConfig(**{**base_cfg.__dict__, "sma_window": sma, "short_lb": short_lb, "long_lb": long_lb})
            r = run_backtest(open_df, close_df, start, end, c, mode="tactical_v22", label=f"SMA{sma}_{short_lb}_{long_lb}")
            calmars.append(r.calmar)
            lines.append(
                f"| {sma} | {short_lb}/{long_lb} | {r.cagr*100:.2f}% | "
                f"{r.post_liq_cagr*100:.2f}% | {r.max_drawdown*100:.2f}% | {r.calmar:.2f} |"
            )
    min_c, max_c = min(calmars), max(calmars)
    ratio = (min_c / max_c) if max_c > 0 else 0.0
    lines.append("")
    lines.append(
        f"- **Plateau Stability Ratio (Min/Max Calmar):** `{ratio:.2f}` "
        f"(`{'PASS' if ratio >= 0.60 else 'WARN: parameter cliff'}`)"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tactical ETF Rotation v2.2.1 NSE Validator")
    parser.add_argument("--self-test", action="store_true", help="Run built-in 11-test unit suite")
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--data-dir", type=Path, help="Folder with <TICKER>.csv files")
    src.add_argument("--fetch-yf", action="store_true", help="Download live NSE ETFs via yfinance")
    src.add_argument("--demo-synthetic", action="store_true", help="Run deterministic multi-regime demo")

    parser.add_argument("--capital", type=float, default=500_000.0, help="Initial capital in INR")
    parser.add_argument("--epi-100", action="store_true", help="Assume 100% upfront EPI (skip 80/20 split)")
    parser.add_argument("--apply-tri-td", action="store_true", help="Opt-in: apply TRI proxy TD drag to pre-listing CSVs")
    parser.add_argument("--plateau", action="store_true", help="Run Gate 4 plateau sweep across ALL periods")
    parser.add_argument("--trade-log", action="store_true", help="Print quarterly signal & executed fill diagnostics")
    parser.add_argument("--trade-log-dir", type=Path, help="Optional folder to save full signal/fill CSV logs")
    parser.add_argument("--summary-md", type=Path, help="Optional Markdown output path (e.g. GITHUB_STEP_SUMMARY)")
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        if not (args.data_dir or args.fetch_yf or args.demo_synthetic):
            return

    if not (args.data_dir or args.fetch_yf or args.demo_synthetic):
        parser.error("Provide --self-test or one of --data-dir, --fetch-yf, --demo-synthetic.")

    if args.data_dir:
        open_df, close_df, raw_spans = load_from_csv_dir(args.data_dir, apply_tri_td=args.apply_tri_td)
    elif args.fetch_yf:
        open_df, close_df, raw_spans = load_from_yfinance()
    else:
        open_df, close_df, raw_spans = generate_synthetic_demo()

    span_md = format_data_span_markdown(close_df, raw_spans)

    core_ready_dates = []
    for core_t in ("NIFTYBEES", "GOLDBEES"):
        if core_t not in close_df.columns or "LIQUIDCASE" not in close_df.columns:
            print(span_md)
            print(f"ERROR: Missing required column {core_t} or LIQUIDCASE.", file=sys.stderr)
            sys.exit(1)
        pair_idx = close_df[[core_t, "LIQUIDCASE"]].dropna().index
        if len(pair_idx) <= 253:
            print(span_md)
            print(f"ERROR: {core_t} has only {len(pair_idx)} aligned bars; need > 253.", file=sys.stderr)
            sys.exit(1)
        core_ready_dates.append(pair_idx[253])
    core_ready_ts = max(core_ready_dates)

    header = (
        f"## Tactical ETF Rotation v2.2.1 Validation Report\n\n"
        f"- **Architecture:** Permanent `25% GOLDBEES` + `≥15% LIQUIDCASE` | Quarterly `60%` Equity Rotation (`BULL` deadband `-0.25`, `BEAR` floor `> 0.0`)\n"
        f"- **Data Span:** `{close_df.index[0].date()}` → `{close_df.index[-1].date()}` ({len(close_df)} trading days) | **Core Ready:** `{core_ready_ts.date()}`\n"
        f"- **Capital:** ₹{args.capital:,.0f} | **Execution:** "
        f"{'100% EPI single-day fill' if args.epi_100 else '80% T+1 / 20% T+2 SEBI split'} | **Static Benchmarks:** `≥370d LTCG-safe annual + 3% drift`\n"
        f"- **Tax Regimes:** `30% Slab` vs `FY 2026-27 New Regime (₹0 other income, progressive slab + ₹4L basic exemption + 87A marginal relief)`\n"
    )
    md_sections = [header, span_md]
    print(header)
    print(span_md)

    ran_windows = []
    for p_name, p_start, p_end, use_mom30 in VALIDATION_PERIODS:
        end_bound = pd.Timestamp(p_end) if p_end is not None else close_df.index[-1]
        if close_df.index[-1] < pd.Timestamp(p_start) or close_df.index[0] > end_bound:
            continue

        eff_start_ts = max(pd.Timestamp(p_start), core_ready_ts)
        period_notes: List[str] = []

        if p_name == "P2_2020_2023_Live3ETF_OOS":
            period_notes.append("- **OOS Holdout Notice:** Untouched 2020–2023 live 3-ETF period (do not tune parameters to this window).")

        if use_mom30 and "MOM30IETF" in close_df.columns:
            mom_pair = close_df[["MOM30IETF", "LIQUIDCASE"]].dropna().index
            if len(mom_pair) > 253:
                mom_ready_ts = mom_pair[253]
                if mom_ready_ts > eff_start_ts:
                    period_notes.append(
                        f"- **Warmup Alignment:** Start shifted to `{mom_ready_ts.date()}` so "
                        f"`MOM30IETF` has 253 live warmup bars (apples-to-apples vs Buy & Hold)."
                    )
                    eff_start_ts = mom_ready_ts

        eff_end_ts = min(end_bound, close_df.index[-1])
        if (eff_end_ts - eff_start_ts).days < 180:
            continue

        eff_start, eff_end = eff_start_ts.strftime("%Y-%m-%d"), eff_end_ts.strftime("%Y-%m-%d")
        active_eq = EQUITY_ETFS if use_mom30 else [t for t in EQUITY_ETFS if t != "MOM30IETF"]
        coverage_line = describe_equity_coverage(close_df, active_eq, eff_start_ts, eff_end_ts)

        mom_first = close_df["MOM30IETF"].first_valid_index() if "MOM30IETF" in close_df.columns else None
        mom_avail = bool(use_mom30 and mom_first is not None and mom_first <= eff_start_ts)
        sf_label = "Static 30NIF/30MOM/25G/15L" if mom_avail else "Static 30NIF/30JUN/25G/15L"

        base_30 = StrategyConfig(
            initial_capital=args.capital,
            tax_regime="flat_30",
            epi_100=args.epi_100,
            include_mom30=use_mom30,
        )
        base_nr = StrategyConfig(
            initial_capital=args.capital,
            tax_regime="new_regime_zero_other",
            epi_100=args.epi_100,
            include_mom30=use_mom30,
        )

        tac_30 = run_backtest(
            open_df, close_df, eff_start, eff_end, base_30, "tactical_v22",
            "Tactical v2.2.1 (30% Slab)", log_trades=args.trade_log
        )
        results: List[BacktestResult] = [
            tac_30,
            run_backtest(open_df, close_df, eff_start, eff_end, base_nr, "tactical_v22", "Tactical v2.2.1 (NewRegime 0)"),
            run_backtest(open_df, close_df, eff_start, eff_end, base_30, "bh_nifty", "NIFTYBEES Buy & Hold"),
            run_backtest(open_df, close_df, eff_start, eff_end, base_30, "static_60_20_20", "Static 60/20/20 (30% Slab)"),
            run_backtest(open_df, close_df, eff_start, eff_end, base_nr, "static_60_20_20", "Static 60/20/20 (NewRegime 0)"),
            run_backtest(open_df, close_df, eff_start, eff_end, base_30, "static_30_30_25_15", f"{sf_label} (30% Slab)"),
            run_backtest(open_df, close_df, eff_start, eff_end, base_nr, "static_30_30_25_15", f"{sf_label} (NewRegime 0)"),
        ]
        if mom_avail:
            results.insert(
                3,
                run_backtest(open_df, close_df, eff_start, eff_end, base_30, "bh_mom30", "MOM30IETF Buy & Hold"),
            )

        gate_lines = evaluate_gates({r.name: r for r in results}, sf_label)
        block = format_period_markdown(
            f"{p_name} ({eff_start} → {eff_end})",
            coverage_line,
            period_notes,
            results,
            gate_lines,
        )
        print(block)
        md_sections.append(block)

        if args.trade_log:
            log_md = format_trade_log_markdown(p_name, tac_30)
            print(log_md)
            md_sections.append(log_md)
            if args.trade_log_dir:
                args.trade_log_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(tac_30.signal_log).to_csv(args.trade_log_dir / f"{p_name}_signals.csv", index=False)
                pd.DataFrame(tac_30.fill_log).to_csv(args.trade_log_dir / f"{p_name}_fills.csv", index=False)

        ran_windows.append((p_name, eff_start, eff_end, base_30))

    if args.plateau and ran_windows:
        for p_name, s, e, c in ran_windows:
            p_block = run_plateau_sweep(open_df, close_df, p_name, s, e, c)
            print(p_block)
            md_sections.append(p_block)

    if args.summary_md:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_md.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(md_sections) + "\n")


if __name__ == "__main__":
    main()
