from __future__ import annotations

from typing import Any

import numpy as np

from config import HarnessConfig
from cost_sizing import Side, ceil_tick, floor_tick, round_tick, size_position_exact
from data_loader import MarketDay, SymbolDayData
from engine_1m import simulate_single_order_isolated
from strategy_base import ArmSpec, DayPlan, NullResult, PreArmedOrder, StrategyPlugin, TradeRecord


def _compute_profit_factor(pnls: list[float] | np.ndarray) -> float:
    arr = np.asarray(pnls, dtype=float)
    gp = float(arr[arr > 0].sum())
    gl = float(-arr[arr < 0].sum())
    if gl <= 0.0:
        return float("inf") if gp > 0.0 else 0.0
    return gp / gl


class FilteredORBStrategy(StrategyPlugin):
    """
    15-Minute Filtered Opening Range Breakout (ORB) + TOD-RVOL plugin.
    Implements all 4 audited arms (A1/A2 tier-0 Pure Full-OR, B1/B2 tier-1 Fallback Hybrid)
    and matched 1,000-draw Filter-Skill & Direction/Single-Side Drift Monte Carlo nulls.
    """

    uses_bar_close_signals = False

    def arms(self) -> list[ArmSpec]:
        return [
            ArmSpec("A1", "PURE_FULL_OR", "FIXED_TP", complexity_tier=0, description="Pure Full-OR + Fixed Net-2.0R TP"),
            ArmSpec("A2", "PURE_FULL_OR", "EOD_HOLD", complexity_tier=0, description="Pure Full-OR + 15:00 EOD Hold"),
            ArmSpec("B1", "FALLBACK_HYBRID", "FIXED_TP", complexity_tier=1, description="Fallback Hybrid (OR-Mid) + Fixed Net-2.0R TP"),
            ArmSpec("B2", "FALLBACK_HYBRID", "EOD_HOLD", complexity_tier=1, description="Fallback Hybrid (OR-Mid) + 15:00 EOD Hold"),
        ]

    def param_grid(self) -> dict[str, list[Any]]:
        return {
            "tod_rvol_min": [1.50, 1.75, 2.00],
            "k_adr": [1.15, 1.25, 1.35],
        }

    def _build_order_for_stop(
        self,
        sdata: SymbolDayData,
        side: Side,
        entry_px: float,
        raw_sl_px: float,
        stop_label: str,
        arm: ArmSpec,
        k_adr: float,
        cfg: HarnessConfig,
        enforce_rr_and_friction: bool = True,
    ) -> PreArmedOrder | None:
        tick = sdata.tick_size
        s_min = max(cfg.s_min_atr_mult * sdata.atr_14, cfg.s_min_pct * entry_px)

        if side == "LONG":
            sl_px = floor_tick(min(raw_sl_px, entry_px - s_min), tick)
            stop_dist = entry_px - sl_px
            barriers = [lvl for lvl in (sdata.pdh, sdata.high_5d, sdata.high_20d) if lvl > entry_px]
            t_barrier = (min(barriers) - entry_px) if barriers else float("inf")
            t_adr = max(0.0, k_adr * sdata.adr_20 - (entry_px - sdata.or_low))
        else:
            sl_px = ceil_tick(max(raw_sl_px, entry_px + s_min), tick)
            stop_dist = sl_px - entry_px
            barriers = [lvl for lvl in (sdata.pdl, sdata.low_5d, sdata.low_20d) if lvl < entry_px]
            t_barrier = (entry_px - max(barriers)) if barriers else float("inf")
            t_adr = max(0.0, k_adr * sdata.adr_20 - (sdata.or_high - entry_px))

        if stop_dist <= 0.0:
            return None

        t_eff = min(t_barrier, t_adr)
        exit_slip_win = cfg.slippage.s_tp if arm.exit_mode == "FIXED_TP" else cfg.slippage.s_exit
        est_target = min(t_eff, cfg.target_net_rr * stop_dist) if t_eff > 0 else cfg.target_net_rr * stop_dist

        sizing = size_position_exact(
            entry_trigger=entry_px,
            sl_price=sl_px,
            side=side,
            est_target_dist=est_target,
            exit_slip_for_win=exit_slip_win,
            cfg=cfg,
        )
        if sizing.qty < 1:
            return None

        net_rr_avail = (t_eff - sizing.c_win_per_share) / (stop_dist + sizing.c_loss_per_share)
        if enforce_rr_and_friction:
            if sizing.friction_ratio > cfg.max_friction_ratio:
                return None
            if net_rr_avail < cfg.min_net_rr:
                return None

        tp_px: float | None = None
        if arm.exit_mode == "FIXED_TP":
            req_tp_dist = cfg.target_net_rr * (stop_dist + sizing.c_loss_per_share) + sizing.c_win_per_share
            tp_dist = min(req_tp_dist, t_eff) if enforce_rr_and_friction else req_tp_dist
            if tp_dist <= 0.0:
                return None
            tp_px = floor_tick(entry_px + tp_dist, tick) if side == "LONG" else ceil_tick(entry_px - tp_dist, tick)

        tod_rvol = sdata.or_vol / sdata.vol_or_med_20 if sdata.vol_or_med_20 > 0 else 0.0
        return PreArmedOrder(
            symbol=sdata.symbol,
            side=side,
            arm_time=cfg.entry_start,
            expiry_time=cfg.entry_end,
            entry_trigger=entry_px,
            sl_price=sl_px,
            tp_price=tp_px,
            cancel_price=sl_px,
            qty=sizing.qty,
            margin_required=sizing.margin_required,
            planned_risk_inr=sizing.total_loss_inr,
            rank_score=tod_rvol,
            entry_mode="STOP_MARKET",
            meta={
                "tod_rvol": tod_rvol,
                "net_rr_avail": net_rr_avail,
                "friction_ratio": sizing.friction_ratio,
                "stop_used": stop_label,
                "stop_dist": stop_dist,
            },
        )

    def _evaluate_symbol(
        self,
        sdata: SymbolDayData,
        arm: ArmSpec,
        params: dict[str, Any],
        cfg: HarnessConfig,
        side_mode: str,
        bypass_filters: bool = False,
    ) -> PreArmedOrder | None:
        if sdata.prev_close < cfg.min_prev_close or sdata.turnover_med_20 < cfg.min_med_turnover_20d:
            return None
        if sdata.atr_14 <= 0.0 or sdata.adr_20 <= 0.0 or sdata.vol_or_med_20 <= 0.0:
            return None

        if sdata.or_close > sdata.or_open and sdata.or_close >= sdata.vwap_0930:
            side: Side = "LONG"
        elif sdata.or_close < sdata.or_open and sdata.or_close <= sdata.vwap_0930:
            side = "SHORT"
        else:
            return None

        if side_mode == "LONG_ONLY" and side != "LONG":
            return None
        if side_mode == "SHORT_ONLY" and side != "SHORT":
            return None

        tod_rvol = sdata.or_vol / sdata.vol_or_med_20
        if not bypass_filters:
            if tod_rvol < float(params["tod_rvol_min"]):
                return None
            if cfg.max_gap_atr_mult is not None:
                if abs(sdata.or_open - sdata.prev_close) > cfg.max_gap_atr_mult * sdata.atr_14:
                    return None

        tick = sdata.tick_size
        if side == "LONG":
            delta = max(tick, round_tick(cfg.clearance_bps * sdata.or_high, tick))
            entry_px = ceil_tick(sdata.or_high + delta, tick)
            full_sl_raw = sdata.or_low - delta
            mid_sl_raw = 0.5 * (sdata.or_high + sdata.or_low) - delta
        else:
            delta = max(tick, round_tick(cfg.clearance_bps * sdata.or_low, tick))
            entry_px = floor_tick(sdata.or_low - delta, tick)
            full_sl_raw = sdata.or_high + delta
            mid_sl_raw = 0.5 * (sdata.or_high + sdata.or_low) + delta

        k_adr = float(params["k_adr"])
        enforce = not bypass_filters

        order = self._build_order_for_stop(
            sdata, side, entry_px, full_sl_raw, "FULL_OR", arm, k_adr, cfg, enforce_rr_and_friction=enforce
        )
        if order is not None:
            return order

        if arm.stop_mode == "FALLBACK_HYBRID":
            return self._build_order_for_stop(
                sdata, side, entry_px, mid_sl_raw, "OR_MIDPOINT", arm, k_adr, cfg, enforce_rr_and_friction=enforce
            )
        return None

    def generate_day_plan(
        self,
        market_day: MarketDay,
        arm: ArmSpec,
        params: dict[str, Any],
        cfg: HarnessConfig,
        side_mode: str = "BOTH",
    ) -> DayPlan:
        candidates: list[PreArmedOrder] = []
        for sdata in market_day.symbols.values():
            order = self._evaluate_symbol(sdata, arm, params, cfg, side_mode=side_mode, bypass_filters=False)
            if order is not None:
                candidates.append(order)

        candidates.sort(
            key=lambda o: (-o.rank_score, -float(o.meta.get("net_rr_avail", 0.0)), o.symbol)
        )
        return DayPlan(day=market_day.day, pre_armed_orders=candidates[: cfg.max_slots])

    def _sim_at_open(
        self,
        sdata: SymbolDayData,
        entry_ts,
        side: Side,
        stop_dist: float,
        arm: ArmSpec,
        cfg: HarnessConfig,
    ) -> float | None:
        if entry_ts not in sdata.df_1m.index or stop_dist <= 0.0:
            return None
        open_px = float(sdata.df_1m.loc[entry_ts, "open"])
        tick = sdata.tick_size
        sl_p = floor_tick(open_px - stop_dist, tick) if side == "LONG" else ceil_tick(open_px + stop_dist, tick)
        exit_slip_w = cfg.slippage.s_tp if arm.exit_mode == "FIXED_TP" else cfg.slippage.s_exit
        sz = size_position_exact(open_px, sl_p, side, cfg.target_net_rr * stop_dist, exit_slip_w, cfg)
        if sz.qty < 1:
            return None
        tp_p = None
        if arm.exit_mode == "FIXED_TP":
            tp_d = cfg.target_net_rr * (stop_dist + sz.c_loss_per_share) + sz.c_win_per_share
            tp_p = floor_tick(open_px + tp_d, tick) if side == "LONG" else ceil_tick(open_px - tp_d, tick)

        synth = PreArmedOrder(
            symbol=sdata.symbol,
            side=side,
            arm_time=entry_ts.time(),
            expiry_time=cfg.eod_exit,
            entry_trigger=open_px,
            sl_price=sl_p,
            tp_price=tp_p,
            cancel_price=None,
            qty=sz.qty,
            margin_required=sz.margin_required,
            planned_risk_inr=sz.total_loss_inr,
            rank_score=0.0,
            entry_mode="AT_OPEN",
        )
        tr = simulate_single_order_isolated(sdata, synth, arm.name, cfg)
        return tr.net_pnl if tr is not None else None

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
        if not trades:
            return [
                NullResult("Filter-Skill Null", 0.0, float("inf"), 1.0, False, n_draws),
                NullResult("Direction-Drift Null", 0.0, float("inf"), 1.0, False, n_draws),
            ]

        obs_pf = _compute_profit_factor([t.net_pnl for t in trades])
        day_lookup = {md.day: md for md in market_days}

        # --- Null 1: Filter-Skill Null ---
        day_trade_counts: dict[Any, int] = {}
        for t in trades:
            day_trade_counts[t.day] = day_trade_counts.get(t.day, 0) + 1

        pool_pnls_by_day: list[tuple[np.ndarray, int]] = []
        for d, m_d in day_trade_counts.items():
            mday = day_lookup.get(d)
            if mday is None:
                continue
            day_pnls = []
            for sdata in mday.symbols.values():
                cand = self._evaluate_symbol(sdata, arm, params, cfg, side_mode=side_mode, bypass_filters=True)
                if cand is None:
                    continue
                tr = simulate_single_order_isolated(sdata, cand, arm.name, cfg)
                if tr is not None:
                    day_pnls.append(tr.net_pnl)
            if day_pnls:
                pool_pnls_by_day.append((np.asarray(day_pnls, dtype=float), m_d))

        if len(pool_pnls_by_day) < max(1, int(0.8 * len(day_trade_counts))):
            res_null1 = NullResult("Filter-Skill Null", obs_pf, float("inf"), 1.0, False, n_draws)
        else:
            null1_pfs = np.zeros(n_draws, dtype=float)
            for i in range(n_draws):
                sample_pnls = []
                for arr, m_d in pool_pnls_by_day:
                    k = min(m_d, len(arr))
                    idx = rng.choice(len(arr), size=k, replace=False)
                    sample_pnls.extend(arr[idx].tolist())
                null1_pfs[i] = _compute_profit_factor(sample_pnls)
            p95_1 = float(np.percentile(null1_pfs, 95))
            pval_1 = float((np.sum(null1_pfs >= obs_pf) + 1) / (n_draws + 1))
            res_null1 = NullResult("Filter-Skill Null", obs_pf, p95_1, pval_1, obs_pf > p95_1 and pval_1 < 0.05, n_draws)

        # --- Null 2: Matched-Time Direction / Single-Side Drift Null ---
        n_longs = sum(1 for t in trades if t.side == "LONG")
        is_single_side = (n_longs == 0) or (n_longs == len(trades))

        if not is_single_side:
            null2_name = "Direction-Drift Null (Side-Permuted)"
            pair_pnls: list[tuple[float, float]] = []
            covered_longs = 0
            for t in trades:
                mday = day_lookup.get(t.day)
                if mday is None or t.symbol not in mday.symbols:
                    continue
                sdata = mday.symbols[t.symbol]
                stop_dist = float(t.meta.get("stop_dist", abs(t.entry_price - t.sl_price)))
                p_long = self._sim_at_open(sdata, t.entry_ts, "LONG", stop_dist, arm, cfg)
                p_short = self._sim_at_open(sdata, t.entry_ts, "SHORT", stop_dist, arm, cfg)
                if p_long is not None and p_short is not None:
                    pair_pnls.append((p_long, p_short))
                    if t.side == "LONG":
                        covered_longs += 1

            if len(pair_pnls) < max(1, int(0.8 * len(trades))):
                res_null2 = NullResult(null2_name, obs_pf, float("inf"), 1.0, False, n_draws)
            else:
                long_arr = np.array([p[0] for p in pair_pnls], dtype=float)
                short_arr = np.array([p[1] for p in pair_pnls], dtype=float)
                base_mask = np.zeros(len(pair_pnls), dtype=bool)
                base_mask[:covered_longs] = True
                null2_pfs = np.zeros(n_draws, dtype=float)
                for i in range(n_draws):
                    perm = rng.permutation(base_mask)
                    null2_pfs[i] = _compute_profit_factor(np.where(perm, long_arr, short_arr))
                p95_2 = float(np.percentile(null2_pfs, 95))
                pval_2 = float((np.sum(null2_pfs >= obs_pf) + 1) / (n_draws + 1))
                res_null2 = NullResult(null2_name, obs_pf, p95_2, pval_2, obs_pf > p95_2 and pval_2 < 0.05, n_draws)
        else:
            fixed_side: Side = "LONG" if n_longs == len(trades) else "SHORT"
            null2_name = f"Single-Side Drift Null ({fixed_side})"
            trades_by_day: dict[Any, list[TradeRecord]] = {}
            for t in trades:
                trades_by_day.setdefault(t.day, []).append(t)

            day_slot_maps: list[list[dict[str, float]]] = []
            covered_slots = 0
            for d, day_trades in trades_by_day.items():
                mday = day_lookup.get(d)
                if mday is None:
                    continue
                slots_for_day: list[dict[str, float]] = []
                for t in day_trades:
                    sym_pnls: dict[str, float] = {}
                    for sym, sdata in mday.symbols.items():
                        if sdata.prev_close < cfg.min_prev_close or sdata.turnover_med_20 < cfg.min_med_turnover_20d:
                            continue
                        if t.entry_ts not in sdata.df_1m.index:
                            continue
                        open_px = float(sdata.df_1m.loc[t.entry_ts, "open"])
                        delta = max(sdata.tick_size, round_tick(cfg.clearance_bps * open_px, sdata.tick_size))
                        stop_d = max(
                            (sdata.or_high - sdata.or_low) + 2.0 * delta,
                            cfg.s_min_atr_mult * sdata.atr_14,
                            cfg.s_min_pct * open_px,
                        )
                        res = self._sim_at_open(sdata, t.entry_ts, fixed_side, stop_d, arm, cfg)
                        if res is not None:
                            sym_pnls[sym] = res
                    if sym_pnls:
                        slots_for_day.append(sym_pnls)
                        covered_slots += 1
                if slots_for_day:
                    day_slot_maps.append(slots_for_day)

            if covered_slots < max(1, int(0.8 * len(trades))):
                res_null2 = NullResult(null2_name, obs_pf, float("inf"), 1.0, False, n_draws)
            else:
                null2_pfs = np.zeros(n_draws, dtype=float)
                for i in range(n_draws):
                    draw_pnls = []
                    for slots_for_day in day_slot_maps:
                        used_syms: set[str] = set()
                        for sym_pnls in slots_for_day:
                            avail = [s for s in sym_pnls if s not in used_syms] or list(sym_pnls.keys())
                            pick = avail[int(rng.integers(0, len(avail)))]
                            used_syms.add(pick)
                            draw_pnls.append(sym_pnls[pick])
                    null2_pfs[i] = _compute_profit_factor(draw_pnls)
                p95_2 = float(np.percentile(null2_pfs, 95))
                pval_2 = float((np.sum(null2_pfs >= obs_pf) + 1) / (n_draws + 1))
                res_null2 = NullResult(null2_name, obs_pf, p95_2, pval_2, obs_pf > p95_2 and pval_2 < 0.05, n_draws)

        return [res_null1, res_null2]
