from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

import backtest_validator as bv

# --- Defaults ---
CACHE_DIR = Path("data_cache")
INTERVAL = "FIFTEEN_MINUTE"

MIN_BARS_PER_SESSION = 20     # Filters out Muhurat / half-day sessions
ENTRY_START = "09:45"
ENTRY_END = "14:45"
SQUARE_OFF_BAR = "15:00"      # Hard exit at 15:00 bar open (before MIS auto-square-off)

TARGET_DAILY_VOL = 0.01       # 1% daily vol target per stock slot
MAX_LEVERAGE_PER_SLOT = 1.0   # 1.0x unlevered cash equity baseline
BASE_COST_BPS = 8.0           # 8 bps RT (~4 bps/side: STT + fees + slippage)


@dataclass
class SimConfig:
    lookback_days: int = 14
    band_k: float = 1.0
    round_trip_cost_bps: float = BASE_COST_BPS
    delay_bars: int = 0       # 0 = next bar open (t+1); 1 = delayed open (t+2)
    allow_long: bool = True
    allow_short: bool = True
    max_trades_per_day_per_stock: int = 2


def load_cached_data() -> dict[str, pd.DataFrame]:
    data = {}
    for fp in sorted(CACHE_DIR.glob(f"*_{INTERVAL}.parquet")):
        sym = fp.name.replace(f"_{INTERVAL}.parquet", "")
        df = pd.read_parquet(fp).copy()
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df["timestamp"] = ts
        df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        df["date"] = df["timestamp"].dt.date
        df["slot"] = df["timestamp"].dt.strftime("%H:%M")

        bar_counts = df.groupby("date")["timestamp"].transform("count")
        df = df[bar_counts >= MIN_BARS_PER_SESSION].reset_index(drop=True)
        if not df.empty:
            data[sym] = df
    if not data:
        raise FileNotFoundError(f"No parquet files found in {CACHE_DIR}/")
    return data


def prepare_symbol_features(df: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """Computes strictly lagged Noise-Area sigma, prev close, daily vol, and intraday VWAP."""
    df = df.copy()

    daily = (
        df.groupby("date")
        .agg(day_open=("open", "first"), day_close=("close", "last"))
        .sort_index()
    )
    daily["prev_close"] = daily["day_close"].shift(1)
    daily["daily_ret"] = daily["day_close"].pct_change()
    daily["realized_vol"] = (
        daily["daily_ret"].rolling(lookback_days, min_periods=lookback_days).std().shift(1)
    )

    df = df.merge(daily[["day_open", "prev_close", "realized_vol"]], on="date", how="left")
    df["abs_move_from_open"] = (df["close"] / df["day_open"] - 1.0).abs()

    # Rolling lookback-session average per exact HH:MM slot, strictly shifted by 1 session
    df["sigma_t"] = (
        df.groupby("slot")["abs_move_from_open"]
        .transform(lambda s: s.rolling(lookback_days, min_periods=lookback_days).mean().shift(1))
    )

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]
    cum_pv = pv.groupby(df["date"]).cumsum()
    cum_vol = df["volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    df["vwap"] = (cum_pv / cum_vol).ffill()

    return df


def simulate_symbol(sym: str, df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Runs strictly causal bar-by-bar intraday simulation for one stock."""
    half_cost = (cfg.round_trip_cost_bps / 10_000.0) / 2.0
    trades = []

    for date, day_df in df.groupby("date", sort=True):
        day_df = day_df.reset_index(drop=True)
        if day_df["prev_close"].isna().any() or day_df["realized_vol"].isna().any():
            continue

        day_open = float(day_df["day_open"].iloc[0])
        prev_close = float(day_df["prev_close"].iloc[0])
        rvol_daily = max(float(day_df["realized_vol"].iloc[0]), 0.005)
        weight = min(MAX_LEVERAGE_PER_SLOT, TARGET_DAILY_VOL / rvol_daily)

        upper_anchor = max(day_open, prev_close)
        lower_anchor = min(day_open, prev_close)

        pos = 0
        entry_price = 0.0
        entry_time = None
        trades_today = 0
        pending = None
        n_bars = len(day_df)

        for i in range(n_bars):
            row = day_df.iloc[i]
            slot = row["slot"]

            # 1. Execute pending order at bar open
            if pending is not None and i == pending[0]:
                _, action, side = pending
                pending = None
                fill_open = float(row["open"])
                if action == "ENTER" and pos == 0:
                    pos = side
                    entry_price = fill_open * (1.0 + half_cost * pos)
                    entry_time = row["timestamp"]
                    trades_today += 1
                elif action == "EXIT" and pos != 0:
                    exit_price = fill_open * (1.0 - half_cost * pos)
                    net_ret = pos * (exit_price / entry_price - 1.0)
                    trades.append({
                        "symbol": sym,
                        "date": date,
                        "side": "LONG" if pos == 1 else "SHORT",
                        "entry_time": entry_time,
                        "exit_time": row["timestamp"],
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "weight": weight,
                        "net_ret": net_ret,
                        "r_mult": net_ret / rvol_daily,
                        "weighted_ret": net_ret * weight,
                        "exit_reason": "TRAILING_STOP",
                    })
                    pos = 0

            # 2. Hard EOD square-off at SQUARE_OFF_BAR open
            if slot >= SQUARE_OFF_BAR:
                if pos != 0:
                    fill_open = float(row["open"])
                    exit_price = fill_open * (1.0 - half_cost * pos)
                    net_ret = pos * (exit_price / entry_price - 1.0)
                    trades.append({
                        "symbol": sym,
                        "date": date,
                        "side": "LONG" if pos == 1 else "SHORT",
                        "entry_time": entry_time,
                        "exit_time": row["timestamp"],
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "weight": weight,
                        "net_ret": net_ret,
                        "r_mult": net_ret / rvol_daily,
                        "weighted_ret": net_ret * weight,
                        "exit_reason": "EOD_FLAT",
                    })
                    pos = 0
                pending = None
                break

            # 3. Evaluate bar close signals for execution on t + 1 + delay_bars
            sigma_t = row["sigma_t"]
            if pd.isna(sigma_t) or pending is not None:
                continue

            upper_band = upper_anchor * (1.0 + cfg.band_k * sigma_t)
            lower_band = lower_anchor * (1.0 - cfg.band_k * sigma_t)
            close_px = float(row["close"])
            vwap_px = float(row["vwap"])
            exec_idx = i + 1 + cfg.delay_bars

            if exec_idx >= n_bars:
                continue

            if pos == 0:
                if ENTRY_START <= slot <= ENTRY_END and trades_today < cfg.max_trades_per_day_per_stock:
                    if cfg.allow_long and close_px > upper_band:
                        pending = (exec_idx, "ENTER", 1)
                    elif cfg.allow_short and close_px < lower_band:
                        pending = (exec_idx, "ENTER", -1)
            elif pos == 1:
                stop_level = max(upper_band, vwap_px)
                if close_px < stop_level:
                    pending = (exec_idx, "EXIT", 0)
            elif pos == -1:
                stop_level = min(lower_band, vwap_px)
                if close_px > stop_level:
                    pending = (exec_idx, "EXIT", 0)

    return pd.DataFrame(trades)


def compute_metrics(daily_ret: pd.Series, trades_df: pd.DataFrame) -> dict:
    if daily_ret.empty or daily_ret.std(ddof=1) <= 1e-12:
        return {
            "trades": 0, "cagr_pct": 0.0, "daily_sr": 0.0,
            "ann_sharpe": 0.0, "max_dd_pct": 0.0, "win_rate_pct": 0.0, "pf": 0.0,
        }

    equity = (1.0 + daily_ret).cumprod()
    n_years = max(len(daily_ret) / 252.0, 1e-6)
    cagr = (equity.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    daily_sr = float(daily_ret.mean() / daily_ret.std(ddof=1))
    ann_sharpe = daily_sr * np.sqrt(252.0)
    dd = (equity / equity.cummax() - 1.0).min() * 100.0

    if not trades_df.empty:
        r_vals = trades_df["r_mult"].to_numpy(dtype=float)
        wins = r_vals[r_vals > 0].sum()
        losses = -r_vals[r_vals < 0].sum()
        win_rate = (r_vals > 0).mean() * 100.0
        pf = float(wins / losses) if losses > 1e-12 else (float("inf") if wins > 0 else 0.0)
    else:
        win_rate, pf = 0.0, 0.0

    return {
        "trades": len(trades_df),
        "cagr_pct": round(float(cagr), 2),
        "daily_sr": daily_sr,
        "ann_sharpe": round(float(ann_sharpe), 3),
        "max_dd_pct": round(float(dd), 2),
        "win_rate_pct": round(float(win_rate), 2),
        "pf": round(float(pf), 3),
    }


def run_portfolio_backtest(
    raw_data: dict[str, pd.DataFrame], cfg: SimConfig
) -> tuple[pd.DataFrame, pd.Series, dict]:
    all_trades = []
    all_dates = sorted({d for df in raw_data.values() for d in df["date"].unique()})
    n_slots = len(raw_data)

    for sym, df in raw_data.items():
        feat = prepare_symbol_features(df, cfg.lookback_days)
        t_df = simulate_symbol(sym, feat, cfg)
        if not t_df.empty:
            all_trades.append(t_df)

    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    daily_ret = pd.Series(0.0, index=pd.to_datetime(all_dates))

    if not trades_df.empty:
        grouped = trades_df.groupby(pd.to_datetime(trades_df["date"]))["weighted_ret"].sum() / n_slots
        daily_ret.loc[grouped.index] = grouped

    metrics = compute_metrics(daily_ret, trades_df)
    return trades_df, daily_ret, metrics


def run_noise_canary_check(raw_data: dict[str, pd.DataFrame], cfg: SimConfig) -> dict:
    """
    Runs bv.run_noise_canary on the longest-history stock in the cache.
    Rebuilds timestamp/date/slot from the preserved DatetimeIndex.
    """
    ref_sym = max(raw_data, key=lambda s: len(raw_data[s]))
    ref_df = raw_data[ref_sym].set_index("timestamp")[["open", "high", "low", "close", "volume"]]

    def strategy_pf_fn(noise_df: pd.DataFrame) -> float:
        df = noise_df.copy()
        df["timestamp"] = df.index
        df = df.reset_index(drop=True)
        df["date"] = pd.to_datetime(df["timestamp"]).dt.date
        df["slot"] = pd.to_datetime(df["timestamp"]).dt.strftime("%H:%M")

        feat = prepare_symbol_features(df, cfg.lookback_days)
        t_df = simulate_symbol("NOISE", feat, cfg)
        if t_df.empty:
            return 0.0
        r_vals = t_df["r_mult"].to_numpy(dtype=float)
        wins = float(r_vals[r_vals > 0].sum())
        losses = float(-r_vals[r_vals < 0].sum())
        return wins / losses if losses > 1e-12 else 0.0

    print(f"\n[CANARY] Running 20 zero-drift GBM noise runs using {ref_sym} structure...")
    return bv.run_noise_canary(
        real_df=ref_df,
        strategy_pf_fn=strategy_pf_fn,
        n_runs=20,
        max_allowed_pf=1.05,
        base_seed=100,
    )


def main() -> None:
    raw_data = load_cached_data()
    print(f"[DATA] Loaded {len(raw_data)} cached symbols from {CACHE_DIR}/")

    # 1. Baseline Run (14d lookback, k=1.0, 8 bps RT, t+1 open)
    base_cfg = SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=BASE_COST_BPS, delay_bars=0)
    base_trades, base_daily, base_m = run_portfolio_backtest(raw_data, base_cfg)
    print("\n=== BASELINE (14d, k=1.0, 8 bps RT, t+1 open) ===")
    print(base_m)

    # 2. 2x Friction Stress (16 bps RT)
    cost2x_trades, _, cost2x_m = run_portfolio_backtest(
        raw_data, SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=BASE_COST_BPS * 2.0)
    )
    print(f"\n=== 2x FRICTION STRESS ({BASE_COST_BPS * 2.0:.1f} bps RT) ===")
    print(cost2x_m)

    # 3. 1-Bar Entry Delay Stress (t+2 open)
    delay_trades, _, delay_m = run_portfolio_backtest(
        raw_data, SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=BASE_COST_BPS, delay_bars=1)
    )
    print("\n=== 1-BAR DELAY STRESS (t+2 open) ===")
    print(delay_m)

    # 4. Parameter Plateau Grid (3 lookbacks x 3 band_k = 9 trials)
    print("\n=== PARAMETER PLATEAU (8 bps RT) ===")
    trial_daily_sharpes = []
    neighbor_pfs = []
    for lb in (10, 14, 20):
        row_str = []
        for k in (1.0, 1.25, 1.5):
            _, _, m = run_portfolio_backtest(
                raw_data, SimConfig(lookback_days=lb, band_k=k, round_trip_cost_bps=BASE_COST_BPS)
            )
            trial_daily_sharpes.append(m["daily_sr"])
            neighbor_pfs.append(m["pf"])
            row_str.append(f"k={k}: AnnSR={m['ann_sharpe']:.2f}, PF={m['pf']:.2f}, N={m['trades']}")
        print(f"  LB={lb:2d} | " + " | ".join(row_str))

    # 5. Long vs Short & Annual Breakdown
    if not base_trades.empty:
        print("\n=== LONG VS SHORT SPLIT (Baseline) ===")
        for side, grp in base_trades.groupby("side"):
            wr = (grp["r_mult"] > 0).mean() * 100
            exp_r = grp["r_mult"].mean()
            print(f"  {side:5s}: N={len(grp):4d} | WinRate={wr:5.1f}% | Exp={exp_r:+.3f}R")

        print("\n=== ANNUAL RETURNS (Baseline) ===")
        annual = base_daily.groupby(base_daily.index.year).apply(lambda r: ((1 + r).prod() - 1) * 100)
        for yr, ret in annual.items():
            print(f"  {yr}: {ret:+6.2f}%")

        base_trades.to_csv("noise_area_baseline_trades.csv", index=False)

    # 6. Noise Canary (Zero-Drift GBM Lookahead Detector)
    canary_res = run_noise_canary_check(raw_data, base_cfg)

    # 7. Exact backtest_validator.py Kill-Switch Audit
    bv.audit_strategy(
        trade_r=base_trades["r_mult"].to_numpy() if not base_trades.empty else [],
        period_returns=base_daily.to_numpy(),
        trial_sharpes=trial_daily_sharpes,
        n_effective_trials=len(trial_daily_sharpes),
        periods_per_year=252,
        remove_top_k=3,
        trade_r_2x_cost=cost2x_trades["r_mult"].to_numpy() if not cost2x_trades.empty else [],
        trade_r_1bar_delay=delay_trades["r_mult"].to_numpy() if not delay_trades.empty else [],
        neighbor_pfs=neighbor_pfs,
        canary_result=canary_res,
        print_report=True,
    )


if __name__ == "__main__":
    main()
