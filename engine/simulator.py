from dataclasses import dataclass
import math
import numpy as np
import polars as pl
from engine.cost_model import MISCostConfig, round_trip_cost_inr


@dataclass
class Trade:
    date: object
    symbol: str
    side: int
    qty: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    net_pnl_base: float
    net_pnl_stress: float


def simulate_signals(
    df: pl.DataFrame,
    capital_inr: float = 500_000.0,
    max_slots: int = 5,
    last_entry_tod: str = "14:30",
    squareoff_tod: str = "15:15",
    cost_cfg: MISCostConfig = MISCostConfig(),
) -> list[Trade]:
    slot_capital = capital_inr / max_slots
    trades: list[Trade] = []

    for (_, _), g in df.filter(pl.col("eligible")).group_by(
        ["date", "symbol"], maintain_order=True
    ):
        sig = g["signal"].to_numpy()
        if not np.any(sig != 0):
            continue

        tod = g["tod"].to_list()
        opn = g["open"].to_numpy()
        hig = g["high"].to_numpy()
        low = g["low"].to_numpy()
        cls = g["close"].to_numpy()
        vol = g["volume"].to_numpy()
        sl_d = g["sl_dist"].to_numpy()
        tp_d = g["tp_dist"].to_numpy()
        sym = g["symbol"][0]
        dt = g["date"][0]

        n = len(sig)
        in_pos = False
        side = 0
        qty = 0
        entry_px = sl_px = tp_px = 0.0

        for i in range(n - 1):
            if not in_pos:
                if sig[i] != 0 and tod[i] <= last_entry_tod and tod[i + 1] < squareoff_tod:
                    ep = float(opn[i + 1])
                    if ep <= 0 or math.isnan(ep):
                        continue
                    q = int(math.floor(slot_capital / ep))
                    if q < 1:
                        continue
                    side = int(sig[i])
                    qty = q
                    entry_px = ep
                    sl_px = ep - side * float(sl_d[i])
                    tp_px = ep + side * float(tp_d[i])
                    in_pos = True
                    continue

            if in_pos:
                bar_idx = i + 1
                is_locked = (hig[bar_idx] == low[bar_idx]) or (vol[bar_idx] <= 0)
                is_sq = tod[bar_idx] >= squareoff_tod or bar_idx == n - 1
                exit_px = None

                if not is_locked:
                    if side == 1:
                        if low[bar_idx] <= sl_px:
                            exit_px = sl_px
                        elif hig[bar_idx] >= tp_px:
                            exit_px = tp_px
                    else:
                        if hig[bar_idx] >= sl_px:
                            exit_px = sl_px
                        elif low[bar_idx] <= tp_px:
                            exit_px = tp_px

                if exit_px is None and is_sq:
                    exit_px = float(cls[bar_idx])

                if exit_px is not None:
                    buy_v = entry_px * qty if side == 1 else exit_px * qty
                    sell_v = exit_px * qty if side == 1 else entry_px * qty
                    gross = side * (exit_px - entry_px) * qty
                    c_base = round_trip_cost_inr(buy_v, sell_v, cost_cfg, stress=False)
                    c_stress = round_trip_cost_inr(buy_v, sell_v, cost_cfg, stress=True)
                    trades.append(
                        Trade(
                            date=dt,
                            symbol=sym,
                            side=side,
                            qty=qty,
                            entry_price=entry_px,
                            exit_price=exit_px,
                            gross_pnl=gross,
                            net_pnl_base=gross - c_base,
                            net_pnl_stress=gross - c_stress,
                        )
                    )
                    in_pos = False
                    break

    return trades
