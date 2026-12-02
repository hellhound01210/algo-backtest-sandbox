from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time


@dataclass(frozen=True)
class BrokerFeeProfile:
    name: str
    rate: float      # Ad-valorem brokerage rate per leg
    cap: float       # Max brokerage per executed order (INR)
    min_fee: float   # Min brokerage per executed order (INR)


ANGEL_ONE_INTRADAY = BrokerFeeProfile(
    name="angel_one_intraday",
    rate=0.0010,     # 0.10%
    cap=20.0,        # ₹20 cap
    min_fee=5.0,     # ₹5 floor (effective Nov 2025)
)

ZERODHA_INTRADAY = BrokerFeeProfile(
    name="zerodha_intraday",
    rate=0.0003,     # 0.03%
    cap=20.0,
    min_fee=0.0,
)


@dataclass(frozen=True)
class SlippageProfile:
    name: str
    s_entry: float     # Breakout / market entry slippage fraction
    s_sl: float        # Stop-market exit slippage fraction (adverse)
    s_exit: float      # 15:00 EOD market exit slippage fraction
    s_tp: float = 0.0  # Resting limit TP slippage (0.0)


SLIPPAGE_1X = SlippageProfile("1.0x", s_entry=0.0005, s_sl=0.0008, s_exit=0.0005, s_tp=0.0)
SLIPPAGE_1_5X = SlippageProfile("1.5x", s_entry=0.00075, s_sl=0.0012, s_exit=0.00075, s_tp=0.0)


@dataclass(frozen=True)
class HarnessConfig:
    # Session timings (IST)
    or_start: time = time(9, 15)
    or_end: time = time(9, 29)
    entry_start: time = time(9, 30)
    entry_end: time = time(10, 30)
    eod_exit: time = time(15, 0)
    eod_fallback_end: time = time(15, 5)
    min_session_bars: int = 300   # Drops truncated/special sessions (e.g., Muhurat)
    min_or_bars: int = 15         # Drops symbol-days with missing 09:15-09:29 bars

    # Universe liquidity filters (T-1 causal)
    min_prev_close: float = 100.0
    min_med_turnover_20d: float = 5e8  # ₹50 Cr

    # Portfolio & sizing
    capital: float = 200_000.0
    risk_per_trade: float = 2_000.0
    max_notional: float = 500_000.0
    mis_leverage: float = 5.0
    max_slots: int = 3
    daily_kill_switch_r: float = 2.0
    reserve_margin_on_arm: bool = False  # False = software trigger; True = resting exchange SL-M

    # Strategy structural constants
    clearance_bps: float = 0.0003   # 3 bps entry/SL buffer
    s_min_atr_mult: float = 0.20
    s_min_pct: float = 0.0055       # 0.55% stop floor (prevents dead friction zone)
    max_friction_ratio: float = 0.35
    min_net_rr: float = 2.0
    target_net_rr: float = 2.0
    max_gap_atr_mult: float | None = 2.0  # Set None to disable extreme-gap filter

    # 2026 NSE Cash Intraday Statutory Rates (Circular NSE/FA/73061, Mar 1 2026)
    stt_sell_rate: float = 0.00025         # 0.025% on sell-side turnover, rounded half-up to ₹1
    exchange_ipft_rate: float = 0.0000307  # 0.00307% per side (₹307/Cr incl. IPFT)
    sebi_rate: float = 0.000001            # 0.0001% per side (₹10/Cr)
    stamp_buy_rate: float = 0.00003        # 0.003% buy side
    gst_rate: float = 0.18                 # 18% on brokerage + exchange/IPFT + SEBI

    broker: BrokerFeeProfile = field(default_factory=lambda: ANGEL_ONE_INTRADAY)
    slippage: SlippageProfile = field(default_factory=lambda: SLIPPAGE_1X)

    # Validation split & gates
    is_frac: float = 0.50
    val_frac: float = 0.25
    min_trades_is: int = 150
    min_trades_val: int = 75
    min_trades_oos: int = 75
    mc_draws: int = 1000
    random_seed: int = 42
