from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import HarnessConfig
from cost_sizing import Side, calc_round_trip_charges
from data_loader import MarketDay, SymbolDayData
from strategy_base import ArmSpec, BarCloseSignal, PreArmedOrder, StrategyPlugin, TradeRecord


@dataclass
class _OpenPosition:
    symbol: str
    side: Side
    entry_ts: pd.Timestamp
    entry_price: float
    sl_price: float
    tp_price: float | None
    qty: int
    margin_used: float
    planned_risk_inr: float
    meta: dict[str, Any]


def _apply_entry_slip(raw_price: float, side: Side, cfg: HarnessConfig) -> float:
    return raw_price * (1.0 + cfg.slippage.s_entry) if side == "LONG" else raw_price * (1.0 - cfg.slippage.s_entry)


def _apply_sl_slip(raw_price: float, side: Side, cfg: HarnessConfig) -> float:
    return raw_price * (1.0 - cfg.slippage.s_sl) if side == "LONG" else raw_price * (1.0 + cfg.slippage.s_sl)


def _apply_eod_slip(raw_price: float, side: Side, cfg: HarnessConfig) -> float:
    return raw_price * (1.0 - cfg.slippage.s_exit) if side == "LONG" else raw_price * (1.0 + cfg.slippage.s_exit)


def _close_trade(
    pos: _OpenPosition,
    day,
    arm_name: str,
    exit_ts: pd.Timestamp,
    exit_price: float,
    reason: str,
    cfg: HarnessConfig,
) -> TradeRecord:
    gross = pos.qty * (exit_price - pos.entry_price) if pos.side == "LONG" else pos.qty * (pos.entry_price - exit_price)
    charges = calc_round_trip_charges(pos.qty, pos.entry_price, exit_price, pos.side, cfg)["total"]
    net = gross - charges
    return TradeRecord(
        day=day,
        symbol=pos.symbol,
        side=pos.side,
        arm_name=arm_name,
        entry_ts=pos.entry_ts,
        exit_ts=exit_ts,
        entry_price=pos.entry_price,
        exit_price=exit_price,
        sl_price=pos.sl_price,
        tp_price=pos.tp_price,
        qty=pos.qty,
        exit_reason=reason,
        gross_pnl=gross,
        charges=charges,
        net_pnl=net,
        r_multiple=net / cfg.risk_per_trade,
        planned_risk_inr=pos.planned_risk_inr,
        meta=pos.meta,
    )


def _check_exit_on_bar(
    pos: _OpenPosition,
    o: float,
    h: float,
    l: float,
    cfg: HarnessConfig,
) -> tuple[float, str] | None:
    """Worst-case intrabar resolution: SL checked strictly before TP."""
    if pos.side == "LONG":
        if l <= pos.sl_price:
            raw_sl = min(pos.sl_price, o)
            return _apply_sl_slip(raw_sl, "LONG", cfg), "SL"
        if pos.tp_price is not None and h >= pos.tp_price:
            return pos.tp_price, "TP"
    else:
        if h >= pos.sl_price:
            raw_sl = max(pos.sl_price, o)
            return _apply_sl_slip(raw_sl, "SHORT", cfg), "SL"
        if pos.tp_price is not None and l <= pos.tp_price:
            return pos.tp_price, "TP"
    return None


def _is_gapped_past_tp(raw_fill: float, tp_price: float | None, side: Side) -> bool:
    if tp_price is None:
        return False
    return (side == "LONG" and raw_fill >= tp_price) or (side == "SHORT" and raw_fill <= tp_price)


def simulate_single_order_isolated(
    sdata: SymbolDayData,
    order: PreArmedOrder,
    arm_name: str,
    cfg: HarnessConfig,
) -> TradeRecord | None:
    """
    Fast NumPy-backed single-symbol simulator used by matched Monte Carlo null generators.
    Mirrors portfolio engine's exact gap-aware fill, cancel, SL-first, GAP_PAST_TP, and 15:00 EOD rules.
    """
    df = sdata.df_1m
    pos: _OpenPosition | None = None
    active_order: PreArmedOrder | None = order
    last_bar: tuple[pd.Timestamp, float] | None = None

    ts_list = df.index
    times_arr = df.index.time
    o_arr = df["open"].to_numpy(dtype=float)
    h_arr = df["high"].to_numpy(dtype=float)
    l_arr = df["low"].to_numpy(dtype=float)
    c_arr = df["close"].to_numpy(dtype=float)

    for ts, t, o, h, l, c in zip(ts_list, times_arr, o_arr, h_arr, l_arr, c_arr):
        if t < order.arm_time:
            continue

        if t <= cfg.eod_exit:
            last_bar = (ts, c)

        # 1. Pending order handling
        if active_order is not None:
            if active_order.entry_mode == "AT_OPEN":
                raw_fill = o
                triggered = True
                cancelled_intrabar = False
            else:
                if t >= active_order.expiry_time:
                    active_order = None
                    break
                if active_order.cancel_price is not None and (
                    (active_order.side == "LONG" and o <= active_order.cancel_price)
                    or (active_order.side == "SHORT" and o >= active_order.cancel_price)
                ):
                    active_order = None
                    break

                triggered = (
                    (active_order.side == "LONG" and h >= active_order.entry_trigger)
                    or (active_order.side == "SHORT" and l <= active_order.entry_trigger)
                )
                cancelled_intrabar = active_order.cancel_price is not None and (
                    (active_order.side == "LONG" and l <= active_order.cancel_price)
                    or (active_order.side == "SHORT" and h >= active_order.cancel_price)
                )
                raw_fill = (
                    max(active_order.entry_trigger, o)
                    if active_order.side == "LONG"
                    else min(active_order.entry_trigger, o)
                )

            if triggered:
                if _is_gapped_past_tp(raw_fill, active_order.tp_price, active_order.side):
                    if not cfg.reserve_margin_on_arm:
                        active_order = None
                        break
                    fill_px = _apply_entry_slip(raw_fill, active_order.side, cfg)
                    pos = _OpenPosition(
                        symbol=active_order.symbol,
                        side=active_order.side,
                        entry_ts=ts,
                        entry_price=fill_px,
                        sl_price=active_order.sl_price,
                        tp_price=active_order.tp_price,
                        qty=active_order.qty,
                        margin_used=active_order.margin_required,
                        planned_risk_inr=active_order.planned_risk_inr,
                        meta=active_order.meta,
                    )
                    exit_px = _apply_eod_slip(o, pos.side, cfg)
                    return _close_trade(pos, sdata.day, arm_name, ts, exit_px, "GAP_PAST_TP", cfg)

                fill_px = _apply_entry_slip(raw_fill, active_order.side, cfg)
                pos = _OpenPosition(
                    symbol=active_order.symbol,
                    side=active_order.side,
                    entry_ts=ts,
                    entry_price=fill_px,
                    sl_price=active_order.sl_price,
                    tp_price=active_order.tp_price,
                    qty=active_order.qty,
                    margin_used=active_order.margin_required,
                    planned_risk_inr=active_order.planned_risk_inr,
                    meta=active_order.meta,
                )
                active_order = None
                ex = _check_exit_on_bar(pos, o, h, l, cfg)
                if ex is not None:
                    return _close_trade(pos, sdata.day, arm_name, ts, ex[0], ex[1], cfg)
            elif cancelled_intrabar:
                active_order = None
                break
            continue

        # 2. Open position management
        if pos is not None:
            if t >= cfg.eod_exit:
                if t <= cfg.eod_fallback_end:
                    eod_px = _apply_eod_slip(o, pos.side, cfg)
                    reason = "EOD" if t == cfg.eod_exit else "EOD_DATA_GAP"
                    return _close_trade(pos, sdata.day, arm_name, ts, eod_px, reason, cfg)
                break
            ex = _check_exit_on_bar(pos, o, h, l, cfg)
            if ex is not None:
                return _close_trade(pos, sdata.day, arm_name, ts, ex[0], ex[1], cfg)

    if pos is not None and last_bar is not None:
        eod_px = _apply_eod_slip(last_bar[1], pos.side, cfg)
        return _close_trade(pos, sdata.day, arm_name, last_bar[0], eod_px, "EOD_DATA_GAP", cfg)
    return None


def run_backtest(
    strategy: StrategyPlugin,
    market_days: list[MarketDay],
    arm: ArmSpec,
    params: dict[str, Any],
    cfg: HarnessConfig,
    side_mode: str = "BOTH",
) -> list[TradeRecord]:
    """
    Portfolio-level 1-minute simulator supporting both PreArmedOrder and BarCloseSignal lifecycles,
    exact MIS margin ledger (margin_required already divides notional by mis_leverage),
    realized kill switch, and 15:00 IST forced flat exit.
    """
    all_trades: list[TradeRecord] = []
    max_margin_budget = cfg.capital
    kill_threshold_inr = -cfg.daily_kill_switch_r * cfg.risk_per_trade

    for mday in market_days:
        plan = strategy.generate_day_plan(mday, arm, params, cfg, side_mode=side_mode)

        pending: dict[str, PreArmedOrder] = {}
        queued_signals: list[BarCloseSignal] = []
        open_pos: dict[str, _OpenPosition] = {}
        traded_symbols: set[str] = set()
        margin_used = 0.0
        realized_day_pnl = 0.0
        kill_triggered = False

        for order in plan.pre_armed_orders:
            if len(pending) >= cfg.max_slots:
                break
            if cfg.reserve_margin_on_arm:
                if margin_used + order.margin_required > max_margin_budget:
                    continue
                margin_used += order.margin_required
            pending[order.symbol] = order

        if not pending and not strategy.uses_bar_close_signals:
            continue

        watch_symbols = set(mday.symbols.keys()) if strategy.uses_bar_close_signals else set(pending.keys())
        ts_set: set[pd.Timestamp] = set()
        bar_maps: dict[str, dict[pd.Timestamp, tuple[float, float, float, float]]] = {}
        last_seen_bar: dict[str, tuple[pd.Timestamp, float]] = {}

        for sym in watch_symbols:
            sdata = mday.symbols.get(sym)
            if sdata is None:
                continue
            df = sdata.df_1m
            sub = df[(df.index.time >= cfg.entry_start) & (df.index.time <= cfg.eod_fallback_end)]
            if sub.empty:
                continue
            bmap: dict[pd.Timestamp, tuple[float, float, float, float]] = {}
            for ts, o, h, l, c in zip(sub.index, sub["open"], sub["high"], sub["low"], sub["close"]):
                bmap[ts] = (float(o), float(h), float(l), float(c))
                ts_set.add(ts)
            bar_maps[sym] = bmap

        for ts in sorted(ts_set):
            t = ts.time()

            # A. Execute queued next-bar-open BarCloseSignals (Strategy #2 lifecycle)
            if queued_signals:
                if not kill_triggered and t <= cfg.entry_end:
                    for sig in sorted(queued_signals, key=lambda s: (-s.rank_score, s.symbol)):
                        if sig.symbol in open_pos or sig.symbol in traded_symbols:
                            continue
                        if len(open_pos) + len(pending) >= cfg.max_slots:
                            break
                        bar = bar_maps.get(sig.symbol, {}).get(ts)
                        if bar is None:
                            continue
                        o, h, l, c = bar
                        if _is_gapped_past_tp(o, sig.tp_price, sig.side):
                            continue
                        if margin_used + sig.margin_required > max_margin_budget:
                            continue
                        fill_px = _apply_entry_slip(o, sig.side, cfg)
                        pos = _OpenPosition(
                            symbol=sig.symbol,
                            side=sig.side,
                            entry_ts=ts,
                            entry_price=fill_px,
                            sl_price=sig.sl_price,
                            tp_price=sig.tp_price,
                            qty=sig.qty,
                            margin_used=sig.margin_required,
                            planned_risk_inr=sig.planned_risk_inr,
                            meta=sig.meta,
                        )
                        open_pos[sig.symbol] = pos
                        traded_symbols.add(sig.symbol)
                        margin_used += sig.margin_required
                queued_signals = []

            # B. Process existing open positions (EOD exit or intrabar SL/TP)
            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                bar = bar_maps.get(sym, {}).get(ts)
                if bar is None:
                    continue
                o, h, l, c = bar
                if t <= cfg.eod_exit:
                    last_seen_bar[sym] = (ts, c)

                if t >= cfg.eod_exit:
                    eod_px = _apply_eod_slip(o, pos.side, cfg)
                    reason = "EOD" if t == cfg.eod_exit else "EOD_DATA_GAP"
                    tr = _close_trade(pos, mday.day, arm.name, ts, eod_px, reason, cfg)
                    all_trades.append(tr)
                    realized_day_pnl += tr.net_pnl
                    margin_used = max(0.0, margin_used - pos.margin_used)
                    del open_pos[sym]
                    continue

                ex = _check_exit_on_bar(pos, o, h, l, cfg)
                if ex is not None:
                    tr = _close_trade(pos, mday.day, arm.name, ts, ex[0], ex[1], cfg)
                    all_trades.append(tr)
                    realized_day_pnl += tr.net_pnl
                    margin_used = max(0.0, margin_used - pos.margin_used)
                    del open_pos[sym]

            # Realized kill switch cancels remaining pending/queued entries only
            if not kill_triggered and realized_day_pnl <= kill_threshold_inr:
                kill_triggered = True
                if cfg.reserve_margin_on_arm:
                    for ord_rem in pending.values():
                        margin_used = max(0.0, margin_used - ord_rem.margin_required)
                pending.clear()
                queued_signals.clear()

            # C. Process pending PreArmedOrders (deterministic rank_score order)
            for sym in sorted(list(pending.keys()), key=lambda s: (-pending[s].rank_score, s)):
                if kill_triggered or sym not in pending:
                    break
                order = pending[sym]
                if t >= order.expiry_time:
                    if cfg.reserve_margin_on_arm:
                        margin_used = max(0.0, margin_used - order.margin_required)
                    del pending[sym]
                    continue

                bar = bar_maps.get(sym, {}).get(ts)
                if bar is None:
                    continue
                o, h, l, c = bar
                if t <= cfg.eod_exit:
                    last_seen_bar[sym] = (ts, c)

                # Pre-trigger invalidation at bar open
                if order.cancel_price is not None and (
                    (order.side == "LONG" and o <= order.cancel_price)
                    or (order.side == "SHORT" and o >= order.cancel_price)
                ):
                    if cfg.reserve_margin_on_arm:
                        margin_used = max(0.0, margin_used - order.margin_required)
                    del pending[sym]
                    continue

                triggered = (
                    (order.side == "LONG" and h >= order.entry_trigger)
                    or (order.side == "SHORT" and l <= order.entry_trigger)
                )
                cancelled_intrabar = order.cancel_price is not None and (
                    (order.side == "LONG" and l <= order.cancel_price)
                    or (order.side == "SHORT" and h >= order.cancel_price)
                )

                if triggered:
                    raw_fill = (
                        max(order.entry_trigger, o)
                        if order.side == "LONG"
                        else min(order.entry_trigger, o)
                    )

                    if _is_gapped_past_tp(raw_fill, order.tp_price, order.side):
                        if not cfg.reserve_margin_on_arm:
                            del pending[sym]
                            continue
                        fill_px = _apply_entry_slip(raw_fill, order.side, cfg)
                        pos = _OpenPosition(
                            symbol=sym,
                            side=order.side,
                            entry_ts=ts,
                            entry_price=fill_px,
                            sl_price=order.sl_price,
                            tp_price=order.tp_price,
                            qty=order.qty,
                            margin_used=order.margin_required,
                            planned_risk_inr=order.planned_risk_inr,
                            meta=order.meta,
                        )
                        del pending[sym]
                        traded_symbols.add(sym)
                        exit_px = _apply_eod_slip(o, pos.side, cfg)
                        tr = _close_trade(pos, mday.day, arm.name, ts, exit_px, "GAP_PAST_TP", cfg)
                        all_trades.append(tr)
                        realized_day_pnl += tr.net_pnl
                        margin_used = max(0.0, margin_used - pos.margin_used)
                        if realized_day_pnl <= kill_threshold_inr:
                            kill_triggered = True
                            for ord_rem in pending.values():
                                margin_used = max(0.0, margin_used - ord_rem.margin_required)
                            pending.clear()
                            break
                        continue

                    if not cfg.reserve_margin_on_arm:
                        if len(open_pos) >= cfg.max_slots or (margin_used + order.margin_required > max_margin_budget):
                            del pending[sym]
                            continue
                        margin_used += order.margin_required

                    fill_px = _apply_entry_slip(raw_fill, order.side, cfg)
                    pos = _OpenPosition(
                        symbol=sym,
                        side=order.side,
                        entry_ts=ts,
                        entry_price=fill_px,
                        sl_price=order.sl_price,
                        tp_price=order.tp_price,
                        qty=order.qty,
                        margin_used=order.margin_required,
                        planned_risk_inr=order.planned_risk_inr,
                        meta=order.meta,
                    )
                    del pending[sym]
                    traded_symbols.add(sym)

                    ex = _check_exit_on_bar(pos, o, h, l, cfg)
                    if ex is not None:
                        tr = _close_trade(pos, mday.day, arm.name, ts, ex[0], ex[1], cfg)
                        all_trades.append(tr)
                        realized_day_pnl += tr.net_pnl
                        margin_used = max(0.0, margin_used - pos.margin_used)
                        if realized_day_pnl <= kill_threshold_inr:
                            kill_triggered = True
                            if cfg.reserve_margin_on_arm:
                                for ord_rem in pending.values():
                                    margin_used = max(0.0, margin_used - ord_rem.margin_required)
                            pending.clear()
                            break
                    else:
                        open_pos[sym] = pos
                elif cancelled_intrabar:
                    if cfg.reserve_margin_on_arm:
                        margin_used = max(0.0, margin_used - order.margin_required)
                    del pending[sym]

            # D. Bar-close callback for dynamic strategies (e.g., Strategy #2)
            if strategy.uses_bar_close_signals and not kill_triggered and t < cfg.entry_end:
                avail_slots = max(0, cfg.max_slots - len(open_pos) - len(pending))
                avail_margin = max(0.0, max_margin_budget - margin_used)
                if avail_slots > 0 and avail_margin > 0.0:
                    new_sigs = strategy.on_bar_close(
                        ts=ts,
                        market_day=mday,
                        open_symbols=set(open_pos.keys()),
                        traded_symbols=traded_symbols,
                        available_slots=avail_slots,
                        available_margin=avail_margin,
                        arm=arm,
                        params=params,
                        cfg=cfg,
                        side_mode=side_mode,
                    )
                    if new_sigs:
                        queued_signals.extend(new_sigs)

        # Force-close any remaining open trade if 15:00-15:05 bars were absent
        for sym, pos in list(open_pos.items()):
            last_ts, last_close = last_seen_bar.get(sym, (pos.entry_ts, pos.entry_price))
            eod_px = _apply_eod_slip(last_close, pos.side, cfg)
            tr = _close_trade(pos, mday.day, arm.name, last_ts, eod_px, "EOD_DATA_GAP", cfg)
            all_trades.append(tr)

    return all_trades
