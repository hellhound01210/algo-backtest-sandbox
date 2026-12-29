from datetime import timedelta
import math
import os
import numpy as np
import polars as pl

from data.loader import load_parquet_bundle
from engine.cost_model import MISCostConfig, round_trip_cost_inr
from engine.simulator import simulate_signals


def _simulate_1m_from_5m_signals(
    sig_5m: pl.DataFrame,
    df_1m: pl.DataFrame,
    capital_inr: float,
    max_slots: int,
    last_entry_tod: str,
    squareoff_tod: str,
    cost_cfg: MISCostConfig,
) -> np.ndarray:
    """
    Replays 5m entry signals on 1m bars.
    A 5m signal bar timestamped T closes at T + 5m, so entry fills at the first
    1m bar open with timestamp >= T + 5m.
    """
    slot_capital = capital_inr / max_slots
    df_1m = df_1m.with_columns(
        pl.col("timestamp").dt.date().alias("date"),
        pl.col("timestamp").dt.strftime("%H:%M").alias("tod"),
    ).sort(["symbol", "timestamp"])

    # Index 1m bars by (date, symbol) for fast lookup
    bars_1m: dict[tuple, pl.DataFrame] = {
        key: grp
        for key, grp in df_1m.group_by(["date", "symbol"], maintain_order=True)
    }

    entries = (
        sig_5m.filter(
            pl.col("eligible")
            & (pl.col("signal") != 0)
            & (pl.col("tod") <= last_entry_tod)
        )
        .sort(["date", "symbol", "timestamp"])
        .group_by(["date", "symbol"], maintain_order=True)
        .first()
    )

    net_pnls: list[float] = []
    for row in entries.iter_rows(named=True):
        key = (row["date"], row["symbol"])
        g1 = bars_1m.get(key)
        if g1 is None or len(g1) < 2:
            continue

        entry_ts_min = row["timestamp"] + timedelta(minutes=5)
        sub = g1.filter(pl.col("timestamp") >= entry_ts_min)
        if len(sub) < 1:
            continue

        tod = sub["tod"].to_list()
        if tod[0] >= squareoff_tod:
            continue

        opn = sub["open"].to_numpy()
        hig = sub["high"].to_numpy()
        low = sub["low"].to_numpy()
        cls = sub["close"].to_numpy()
        vol = sub["volume"].to_numpy()

        entry_px = float(opn[0])
        if entry_px <= 0 or math.isnan(entry_px):
            continue
        qty = int(math.floor(slot_capital / entry_px))
        if qty < 1:
            continue

        side = int(row["signal"])
        sl_px = entry_px - side * float(row["sl_dist"])
        tp_px = entry_px + side * float(row["tp_dist"])

        exit_px = float(cls[-1])
        for i in range(len(sub)):
            is_locked = (hig[i] == low[i]) or (vol[i] <= 0)
            is_sq = tod[i] >= squareoff_tod or i == len(sub) - 1

            if not is_locked:
                if side == 1:
                    if low[i] <= sl_px:
                        exit_px = sl_px
                        break
                    if hig[i] >= tp_px:
                        exit_px = tp_px
                        break
                else:
                    if hig[i] >= sl_px:
                        exit_px = sl_px
                        break
                    if low[i] <= tp_px:
                        exit_px = tp_px
                        break

            if is_sq:
                exit_px = float(cls[i])
                break

        buy_v = entry_px * qty if side == 1 else exit_px * qty
        sell_v = exit_px * qty if side == 1 else entry_px * qty
        gross = side * (exit_px - entry_px) * qty
        cost = round_trip_cost_inr(buy_v, sell_v, cost_cfg, stress=False)
        net_pnls.append(gross - cost)

    return np.array(net_pnls, dtype=float)


def verify_on_1m(
    sig_5m: pl.DataFrame,
    cfg: dict,
    gates: dict,
    cost_cfg: MISCostConfig,
) -> dict:
    """Runs Gate 7: apples-to-apples 5m vs 1m expectancy retention check."""
    micro_repo = os.getenv("MICRO_DATA_REPO", "hellhound01210/algo-backtest-sandbox")
    df_1m = load_parquet_bundle(
        repo=micro_repo,
        tag=cfg["data"]["micro_release_tag"],
        asset_name=cfg["data"]["micro_asset"],
    )

    syms_1m = set(df_1m["symbol"].unique().to_list())
    dates_1m = set(df_1m["timestamp"].dt.date().unique().to_list())

    matched_5m = sig_5m.filter(
        pl.col("symbol").is_in(list(syms_1m)) & pl.col("date").is_in(list(dates_1m))
    )

    capital = float(cfg["execution"]["capital_inr"])
    max_slots = int(cfg["execution"]["max_concurrent_slots"])
    last_entry = cfg["execution"]["last_entry_ist"]
    squareoff = cfg["execution"]["hard_squareoff_ist"]

    trades_5m = simulate_signals(
        matched_5m,
        capital_inr=capital,
        max_slots=max_slots,
        last_entry_tod=last_entry,
        squareoff_tod=squareoff,
        cost_cfg=cost_cfg,
    )
    pnl_5m = np.array([t.net_pnl_base for t in trades_5m], dtype=float)
    pnl_1m = _simulate_1m_from_5m_signals(
        sig_5m=matched_5m,
        df_1m=df_1m,
        capital_inr=capital,
        max_slots=max_slots,
        last_entry_tod=last_entry,
        squareoff_tod=squareoff,
        cost_cfg=cost_cfg,
    )

    exp_5m = float(np.mean(pnl_5m)) if len(pnl_5m) else 0.0
    exp_1m = float(np.mean(pnl_1m)) if len(pnl_1m) else 0.0
    retention = (exp_1m / exp_5m) if exp_5m > 0 else 0.0
    passed = (exp_1m > 0) and (retention >= gates["min_1m_expectancy_retention"])

    return {
        "passed_1m_gate": passed,
        "matched_trades_5m": int(len(pnl_5m)),
        "matched_trades_1m": int(len(pnl_1m)),
        "expectancy_5m_inr": round(exp_5m, 2),
        "expectancy_1m_inr": round(exp_1m, 2),
        "retention_ratio": round(retention, 3),
    }
