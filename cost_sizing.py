from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Literal

from config import BrokerFeeProfile, HarnessConfig

Side = Literal["LONG", "SHORT"]


def get_nse_tick_size(ref_price: float, override: float | None = None) -> float:
    """
    NSE Cash Market tick slabs (effective Apr 15, 2025; reviewed monthly on prior month-end close).
    Live execution should pass broker contract-master tick via `override`.
    """
    if override is not None and override > 0:
        return float(override)
    if ref_price < 250.0:
        return 0.01
    if ref_price <= 1000.0:
        return 0.05
    if ref_price <= 5000.0:
        return 0.10
    if ref_price <= 10000.0:
        return 0.50
    if ref_price <= 20000.0:
        return 1.00
    return 5.00


def ceil_tick(price: float, tick: float) -> float:
    steps = math.ceil((price - 1e-12) / tick)
    return round(steps * tick, 6)


def floor_tick(price: float, tick: float) -> float:
    steps = math.floor((price + 1e-12) / tick)
    return round(steps * tick, 6)


def round_tick(price: float, tick: float) -> float:
    steps = round(price / tick)
    return round(steps * tick, 6)


def round_half_up_rupee(amount: float) -> float:
    return float(Decimal(f"{amount:.8f}").quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def calc_leg_brokerage(notional: float, broker: BrokerFeeProfile) -> float:
    if notional <= 0.0:
        return 0.0
    raw = max(broker.min_fee, broker.rate * notional)
    return min(broker.cap, raw)


def calc_round_trip_charges(
    qty: int,
    entry_price: float,
    exit_price: float,
    side: Side,
    cfg: HarnessConfig,
) -> dict[str, float]:
    """Exact 2026 NSE equity intraday statutory + brokerage charges for a closed round-trip."""
    if qty <= 0:
        return {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "sebi": 0.0, "stamp": 0.0, "gst": 0.0, "total": 0.0}

    buy_price, sell_price = (entry_price, exit_price) if side == "LONG" else (exit_price, entry_price)
    buy_val = qty * buy_price
    sell_val = qty * sell_price
    turnover = buy_val + sell_val

    brok = calc_leg_brokerage(buy_val, cfg.broker) + calc_leg_brokerage(sell_val, cfg.broker)
    stt = round_half_up_rupee(sell_val * cfg.stt_sell_rate)
    exchange = turnover * cfg.exchange_ipft_rate
    sebi = turnover * cfg.sebi_rate
    stamp = buy_val * cfg.stamp_buy_rate
    gst = (brok + exchange + sebi) * cfg.gst_rate
    total = brok + stt + exchange + sebi + stamp + gst

    return {
        "brokerage": brok,
        "stt": stt,
        "exchange": exchange,
        "sebi": sebi,
        "stamp": stamp,
        "gst": gst,
        "total": total,
    }


@dataclass(frozen=True)
class SizingResult:
    qty: int
    c_win_per_share: float
    c_loss_per_share: float
    total_loss_inr: float
    friction_ratio: float
    margin_required: float


def _worst_case_loss_inr(
    qty: int,
    entry_trigger: float,
    sl_price: float,
    side: Side,
    cfg: HarnessConfig,
) -> tuple[float, float]:
    """Returns (total_net_loss_inr, total_friction_inr) assuming stop-out with configured slippage."""
    if side == "LONG":
        e_fill = entry_trigger * (1.0 + cfg.slippage.s_entry)
        x_fill = sl_price * (1.0 - cfg.slippage.s_sl)
        gross_loss = qty * (e_fill - x_fill)
    else:
        e_fill = entry_trigger * (1.0 - cfg.slippage.s_entry)
        x_fill = sl_price * (1.0 + cfg.slippage.s_sl)
        gross_loss = qty * (x_fill - e_fill)

    charges = calc_round_trip_charges(qty, e_fill, x_fill, side, cfg)["total"]
    net_loss = gross_loss + charges
    struct_loss = qty * abs(entry_trigger - sl_price)
    return net_loss, (net_loss - struct_loss)


def _win_friction_per_share(
    qty: int,
    entry_trigger: float,
    target_dist: float,
    side: Side,
    exit_slip: float,
    cfg: HarnessConfig,
) -> float:
    """Per-share friction (charges + entry slippage + exit slippage) on a winning trade."""
    if qty <= 0:
        return float("inf")
    if side == "LONG":
        e_fill = entry_trigger * (1.0 + cfg.slippage.s_entry)
        tp_raw = entry_trigger + target_dist
        x_fill = tp_raw * (1.0 - exit_slip)
        slip_per_sh = (e_fill - entry_trigger) + (tp_raw - x_fill)
    else:
        e_fill = entry_trigger * (1.0 - cfg.slippage.s_entry)
        tp_raw = max(0.05, entry_trigger - target_dist)
        x_fill = tp_raw * (1.0 + exit_slip)
        slip_per_sh = (entry_trigger - e_fill) + (x_fill - tp_raw)

    charges = calc_round_trip_charges(qty, e_fill, x_fill, side, cfg)["total"]
    return slip_per_sh + (charges / qty)


def size_position_exact(
    entry_trigger: float,
    sl_price: float,
    side: Side,
    est_target_dist: float,
    exit_slip_for_win: float,
    cfg: HarnessConfig,
) -> SizingResult:
    """
    2-pass exact net-risk share sizing:
    Guarantees total stop-out loss (structural + slippage + exact brokerage/statutory) <= risk_per_trade
    and notional <= max_notional, without circular brokerage approximations.
    """
    stop_dist = abs(entry_trigger - sl_price)
    if stop_dist <= 0.0 or entry_trigger <= 0.0:
        return SizingResult(0, float("inf"), float("inf"), 0.0, float("inf"), 0.0)

    max_q_notional = int(cfg.max_notional // entry_trigger)
    if max_q_notional < 1:
        return SizingResult(0, float("inf"), float("inf"), 0.0, float("inf"), 0.0)

    var_rate = (
        cfg.stt_sell_rate
        + 2.0 * (cfg.exchange_ipft_rate + cfg.sebi_rate) * (1.0 + cfg.gst_rate)
        + cfg.stamp_buy_rate
        + cfg.slippage.s_entry
        + cfg.slippage.s_sl
    )
    fixed_brok_cap = 2.0 * (1.0 + cfg.gst_rate) * cfg.broker.cap
    avail_risk = cfg.risk_per_trade - fixed_brok_cap
    if avail_risk > 0:
        q = min(int(avail_risk // (stop_dist + entry_trigger * var_rate)), max_q_notional)
    else:
        q = min(int(cfg.risk_per_trade // (stop_dist + entry_trigger * var_rate)), max_q_notional)
    q = max(q, 0)

    while q < max_q_notional:
        nxt_loss, _ = _worst_case_loss_inr(q + 1, entry_trigger, sl_price, side, cfg)
        if nxt_loss <= cfg.risk_per_trade:
            q += 1
        else:
            break

    while q > 0:
        cur_loss, _ = _worst_case_loss_inr(q, entry_trigger, sl_price, side, cfg)
        if cur_loss <= cfg.risk_per_trade:
            break
        q -= 1

    if q < 1:
        return SizingResult(0, float("inf"), float("inf"), 0.0, float("inf"), 0.0)

    total_loss_inr, total_loss_fric = _worst_case_loss_inr(q, entry_trigger, sl_price, side, cfg)
    c_loss_ps = total_loss_fric / q
    c_win_ps = _win_friction_per_share(q, entry_trigger, max(est_target_dist, stop_dist), side, exit_slip_for_win, cfg)
    margin_req = (q * entry_trigger) / cfg.mis_leverage

    return SizingResult(
        qty=q,
        c_win_per_share=c_win_ps,
        c_loss_per_share=c_loss_ps,
        total_loss_inr=total_loss_inr,
        friction_ratio=c_loss_ps / stop_dist,
        margin_required=margin_req,
    )
