from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any, Literal

import numpy as np
import pandas as pd

from config import HarnessConfig
from cost_sizing import Side
from data_loader import MarketDay

EntryMode = Literal["STOP_MARKET", "AT_OPEN"]


@dataclass(frozen=True)
class ArmSpec:
    name: str
    stop_mode: str
    exit_mode: str
    complexity_tier: int = 0     # 0 = baseline/simple, 1 = complex/hybrid (used by generic Parsimony rule)
    description: str = ""


@dataclass
class PreArmedOrder:
    symbol: str
    side: Side
    arm_time: time
    expiry_time: time            # Exclusive cutoff (e.g., 10:30 cancels before the 10:30 bar opens)
    entry_trigger: float
    sl_price: float
    tp_price: float | None       # None for EOD Hold
    cancel_price: float | None   # Cancel pending trigger if breached pre-fill
    qty: int
    margin_required: float
    planned_risk_inr: float
    rank_score: float
    entry_mode: EntryMode = "STOP_MARKET"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class BarCloseSignal:
    """Dynamic signal lifecycle for bar-close strategies (e.g., PDH/PDL Sweep & Reclaim)."""
    symbol: str
    side: Side
    signal_ts: pd.Timestamp
    sl_price: float
    tp_price: float | None
    qty: int
    margin_required: float
    planned_risk_inr: float
    rank_score: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DayPlan:
    day: date
    pre_armed_orders: list[PreArmedOrder] = field(default_factory=list)


@dataclass
class TradeRecord:
    day: date
    symbol: str
    side: Side
    arm_name: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_price: float
    exit_price: float
    sl_price: float
    tp_price: float | None
    qty: int
    exit_reason: str             # "SL", "TP", "EOD", "EOD_DATA_GAP", "GAP_PAST_TP"
    gross_pnl: float
    charges: float
    net_pnl: float
    r_multiple: float            # net_pnl / cfg.risk_per_trade
    planned_risk_inr: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NullResult:
    null_name: str
    observed_pf: float
    p95_null_pf: float
    p_value: float
    passed: bool
    n_draws: int


class StrategyPlugin(ABC):
    uses_bar_close_signals: bool = False

    @abstractmethod
    def arms(self) -> list[ArmSpec]:
        ...

    @abstractmethod
    def param_grid(self) -> dict[str, list[Any]]:
        ...

    @abstractmethod
    def generate_day_plan(
        self,
        market_day: MarketDay,
        arm: ArmSpec,
        params: dict[str, Any],
        cfg: HarnessConfig,
        side_mode: str = "BOTH",
    ) -> DayPlan:
        ...

    def on_bar_close(
        self,
        ts: pd.Timestamp,
        market_day: MarketDay,
        open_symbols: set[str],
        traded_symbols: set[str],
        available_slots: int,
        available_margin: float,
        arm: ArmSpec,
        params: dict[str, Any],
        cfg: HarnessConfig,
        side_mode: str = "BOTH",
    ) -> list[BarCloseSignal]:
        return []

    @abstractmethod
    def run_matched_nulls(
        self,
        trades: list[TradeRecord],
        market_days: list[MarketDay],
        arm: ArmSpec,
        params: dict[str, Any],
        cfg: HarnessConfig,
        side_mode: str,
        n_draws: int,
        rng: np.random.Generator,
    ) -> list[NullResult]:
        ...
