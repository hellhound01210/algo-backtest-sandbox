from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

# Optional direct hook into your existing backtest_validator.py
try:
    import backtest_validator as bv
    HAS_VALIDATOR = True
except ImportError:
    HAS_VALIDATOR = False

# --- Defaults ---
CACHE_DIR = Path("data_cache")
INTERVAL = "FIFTEEN_MINUTE"
INITIAL_CAPITAL = 500_000.0

# NSE 15-min candle timestamps: 09:15 (09:15-09:30) ... 15:00 (15:00-15:15)
MIN_BARS_PER_SESSION = 20     # Filters out Muhurat / half-day sessions
ENTRY_START = "09:45"
ENTRY_END = "14:45"
SQUARE_OFF_BAR = "15:00"      # Exits at 15:00 bar open (15:00 IST), before MIS auto-square-off

TARGET_DAILY_VOL = 0.01       # 1% daily vol target per stock slot
MAX_LEVERAGE_PER_SLOT = 1.0   # 1.0x unlevered cash equity baseline


@dataclass
class SimConfig:
    lookback_days: int = 14
    band_k: float = 1.0
    round_trip_cost_bps: float = 8.0   # 8 bps RT (~4 bps/side: STT + fees + slippage)
    delay_bars: int = 0                # 0 = next bar open (t+1); 1 = delayed open (t+2)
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

        # Keep only normal full trading sessions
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

    # Session open & previous session close (lagged by 1 full day)
    daily = (
        df.groupby("date")
        .agg(day_open=("open", "first"), day_close=("close", "last"))
        .sort_index()
    )
    daily["prev_close"] = daily["day_close"].shift(1)
    daily["daily_ret"] = daily["day_close"].pct_change()
    # Realized daily volatility lagged by 1 day for position sizing
    daily["realized_vol"] = (
        daily["daily_ret"].rolling(lookback_days, min_periods=lookback_days).std().shift(1)
    )

    df = df.merge(daily[["day_open", "prev_close", "realized_vol"]], on="date", how="left")

    # Absolute return from today's open at each HH:MM slot
    df["abs_move_from_open"] = (df["close"] / df["day_open"] - 1.0).abs()

    # Rolling lookback-session average per exact HH:MM slot, strictly shifted by 1 session
    df["sigma_t"] = (
        df.groupby("slot")["abs_move_from_open"]
        .transform(lambda s: s.rolling(lookback_days, min_periods=lookback_days).mean().shift(1))
    )

    # Session cumulative VWAP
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

        day_open = day_df["day_open"].iloc[0]
        prev_close = day_df["prev_close"].iloc[0]
        rvol_daily = max(float(day_df["realized_vol"].iloc[0]), 0.005)
        weight = min(MAX_LEVERAGE_PER_SLOT, TARGET_DAILY_VOL / rvol_daily)

        upper_anchor = max(day_open, prev_close)
        lower_anchor = min(day_open, prev_close)

        pos = 0                # +1 long, -1 short, 0 flat
        entry_price = 0.0
        entry_time = None
        trades_today = 0

        # Pending order queue: (exec_index, action, side)
        # action in {"ENTER", "EXIT"}
        pending = None
        n_bars = len(day_df)

        for i in range(n_bars):
            row = day_df.iloc[i]
            slot = row["slot"]

            # 1. Execute any pending order scheduled for this bar's open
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
                    gross_ret = pos * (fill_open / (entry_price / (1.0 + half_cost * pos)) - 1.0)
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
                        "gross_ret": gross_ret,
                        "net_ret": net_ret,
                        "weighted_ret": net_ret * weight,
                        "exit_reason": "TRAILING_STOP",
                    })
                    pos = 0

            # 2. Hard EOD square-off at SQUARE_OFF_BAR open (15:00 IST)
            if slot >= SQUARE_OFF_BAR:
                if pos != 0:
                    fill_open = float(row["open"])
                    exit_price = fill_open * (1.0 - half_cost * pos)
                    raw_entry = entry_price / (1.0 + half_cost * pos)
                    gross_ret = pos * (fill_open / raw_entry - 1.0)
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
                        "gross_ret": gross_ret,
                        "net_ret": net_ret,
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
        # Equal capital slot allocation across the basket (1 / N_slots per stock)
        grouped = trades_df.groupby(pd.to_datetime(trades_df["date"]))["weighted_ret"].sum() / n_slots
        daily_ret.loc[grouped.index] = grouped

    metrics = compute_metrics(daily_ret, trades_df)
    return trades_df, daily_ret, metrics


def compute_metrics(daily_ret: pd.Series, trades_df: pd.DataFrame) -> dict:
    if daily_ret.empty or daily_ret.std() == 0:
        return {"trades": 0, "cagr_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0, "win_rate_pct": 0.0, "pf": 0.0}

    equity = (1.0 + daily_ret).cumprod()
    n_years = max(len(daily_ret) / 252.0, 1e-6)
    cagr = (equity.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252.0)
    dd = (equity / equity.cummax() - 1.0).min() * 100.0

    if not trades_df.empty:
        wins = trades_df[trades_df["net_ret"] > 0]["net_ret"]
        losses = trades_df[trades_df["net_ret"] <= 0]["net_ret"]
        win_rate = (len(wins) / len(trades_df)) * 100.0
        pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    else:
        win_rate, pf = 0.0, 0.0

    return {
        "trades": len(trades_df),
        "cagr_pct": round(float(cagr), 2),
        "sharpe": round(float(sharpe), 3),
        "max_dd_pct": round(float(dd), 2),
        "win_rate_pct": round(float(win_rate), 2),
        "pf": round(float(pf), 2),
    }


def main() -> None:
    raw_data = load_cached_data()
    print(f"[DATA] Loaded {len(raw_data)} cached symbols from {CACHE_DIR}/")

    # 1. Baseline Run (14d lookback, k=1.0, 8 bps RT, t+1 open)
    base_cfg = SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=8.0, delay_bars=0)
    base_trades, base_daily, base_m = run_portfolio_backtest(raw_data, base_cfg)
    print("\n=== BASELINE (14d, k=1.0, 8 bps RT, t+1 open) ===")
    print(base_m)

    # 2. Cost Stress Sweep (6, 8, 12 bps RT)
    print("\n=== COST STRESS SWEEP ===")
    cost_results = {}
    for bps in (6.0, 8.0, 12.0):
        _, d_ret, m = run_portfolio_backtest(
            raw_data, SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=bps)
        )
        cost_results[bps] = (d_ret, m)
        print(f"  {bps:4.1f} bps RT -> {m}")

    # 3. Execution Delay Stress (t+2 open)
    print("\n=== EXECUTION DELAY STRESS (+1 bar / t+2 open) ===")
    _, delay_daily, delay_m = run_portfolio_backtest(
        raw_data, SimConfig(lookback_days=14, band_k=1.0, round_trip_cost_bps=8.0, delay_bars=1)
    )
    print(f"  Delay +1 bar -> {delay_m}")

    # 4. Parameter Plateau Grid (lookback x band_k)
    print("\n=== PARAMETER PLATEAU (Sharpe / PF @ 8 bps RT) ===")
    neighbor_sharpes = []
    for lb in (10, 14, 20):
        row_str = []
        for k in (1.0, 1.25, 1.5):
            _, _, m = run_portfolio_backtest(
                raw_data, SimConfig(lookback_days=lb, band_k=k, round_trip_cost_bps=8.0)
            )
            neighbor_sharpes.append(m["sharpe"])
            row_str.append(f"k={k}: Sh={m['sharpe']:.2f} (PF={m['pf']:.2f}, N={m['trades']})")
        print(f"  LB={lb:2d} | " + " | ".join(row_str))

    # 5. Long vs Short & Annual Breakdown
    if not base_trades.empty:
        print("\n=== LONG VS SHORT SPLIT (Baseline) ===")
        for side, grp in base_trades.groupby("side"):
            wr = (grp["net_ret"] > 0).mean() * 100
            avg_bps = grp["net_ret"].mean() * 10_000
            print(f"  {side:5s}: N={len(grp):4d} | WinRate={wr:5.1f}% | AvgNet={avg_bps:+6.2f} bps")

        print("\n=== ANNUAL RETURNS (Baseline) ===")
        annual = base_daily.groupby(base_daily.index.year).apply(lambda r: ((1 + r).prod() - 1) * 100)
        for yr, ret in annual.items():
            print(f"  {yr}: {ret:+6.2f}%")

        base_trades.to_csv("noise_area_baseline_trades.csv", index=False)

    # 6. Wire into backtest_validator.py
    if HAS_VALIDATOR:
        print("\n=== RUNNING backtest_validator.py AUDIT ===")
        try:
            # Adjust keyword names if your backtest_validator.py signature differs
            report = bv.audit_strategy(
                returns=base_daily,
                cost_stressed_returns=cost_results[12.0][0],
                delayed_returns=delay_daily,
                neighbor_sharpes=neighbor_sharpes,
                n_trials=9,  # 3 lookbacks x 3 band_k values tested above
            )
            print(report)
        except TypeError as exc:
            print(f"[VALIDATOR SIGNATURE NOTE] Match your audit_strategy() args: {exc}")
            print("Available variables ready to pass: base_daily, cost_results[12.0][0], delay_daily, neighbor_sharpes")
    else:
        print("\n[INFO] backtest_validator.py not found in working dir — standalone audit printed above.")


if __name__ == "__main__":
    main()
