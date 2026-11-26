import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# Liquid NSE Large + Midcap Universe with Sector Mapping (for 30% sector cap)
UNIVERSE_SECTORS: Dict[str, str] = {
    # Banking & Financials
    "HDFCBANK.NS": "FIN", "ICICIBANK.NS": "FIN", "SBIN.NS": "FIN", "AXISBANK.NS": "FIN",
    "KOTAKBANK.NS": "FIN", "BAJFINANCE.NS": "FIN", "BAJAJFINSV.NS": "FIN", "SHRIRAMFIN.NS": "FIN",
    "CHOLAFIN.NS": "FIN", "INDUSINDBK.NS": "FIN", "SBILIFE.NS": "FIN", "HDFCLIFE.NS": "FIN",
    "PFC.NS": "FIN", "RECLTD.NS": "FIN", "CDSL.NS": "FIN",
    # IT
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "LTIM.NS": "IT", "PERSISTENT.NS": "IT", "COFORGE.NS": "IT",
    # Energy, Oil & Power
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "NTPC.NS": "ENERGY", "POWERGRID.NS": "ENERGY",
    "COALINDIA.NS": "ENERGY", "BPCL.NS": "ENERGY", "TATAPOWER.NS": "ENERGY",
    # Auto
    "M&M.NS": "AUTO", "MARUTI.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO",
    "HEROMOTOCO.NS": "AUTO", "TVSMOTOR.NS": "AUTO",
    # Metals & Materials
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "JINDALSTEL.NS": "METALS", "VEDL.NS": "METALS", "ULTRACEMCO.NS": "METALS",
    "GRASIM.NS": "METALS", "PIDILITIND.NS": "METALS",
    # Pharma & Healthcare
    "SUNPHARMA.NS": "PHARMA", "DRREDDY.NS": "PHARMA", "CIPLA.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA", "LUPIN.NS": "PHARMA",
    # FMCG & Consumer
    "ITC.NS": "FMCG", "HINDUNILVR.NS": "FMCG", "NESTLEIND.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TITAN.NS": "FMCG", "TRENT.NS": "FMCG", "TATACONSUM.NS": "FMCG",
    # Industrials, Infra & Telecom
    "LT.NS": "INFRA", "BHARTIARTL.NS": "INFRA", "BEL.NS": "INFRA", "HAL.NS": "INFRA",
    "SIEMENS.NS": "INFRA", "ABB.NS": "INFRA", "CUMMINSIND.NS": "INFRA", "INDIGO.NS": "INFRA",
}


@dataclass
class Position:
    ticker: str
    sleeve: str  # "A" or "B"
    shares: int
    entry_price: float
    entry_idx: int
    stop_price: float


def download_market_data(years: int) -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    tickers = list(UNIVERSE_SECTORS.keys())
    period = f"{years + 1}y"  # Extra 1y warmup for 200-DMA and 126-day momentum
    print(f"Downloading {period} daily OHLCV for {len(tickers)} NSE stocks + ^NSEI...")

    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    fields = {}
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df = raw[col].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[col]].copy()
        df = df.dropna(axis=1, thresh=260).ffill()
        fields[col] = df

    common_cols = set(fields["Close"].columns)
    for col in ["Open", "High", "Low", "Volume"]:
        common_cols &= set(fields[col].columns)
    common_cols = sorted(common_cols)
    for col in fields:
        fields[col] = fields[col][common_cols]

    bench_raw = yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False)
    bench_close = bench_raw["Close"].squeeze().dropna()
    bench_close = bench_close.reindex(fields["Close"].index).ffill()

    print(f"Loaded {len(common_cols)} valid tickers across {len(fields['Close'])} trading days.")
    return fields, bench_close


def rolling_log_r2(close: pd.DataFrame, window: int = 90) -> pd.DataFrame:
    """Vectorized R^2 of log-price vs time; clamped to 0 for negative slopes."""
    log_p = np.log(close.replace(0, np.nan))
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_demean = x - x_mean
    x_ss = np.sum(x_demean ** 2)

    out = np.full(log_p.shape, np.nan)
    vals = log_p.to_numpy()
    for i in range(window - 1, len(vals)):
        y = vals[i - window + 1 : i + 1]
        y_mean = np.nanmean(y, axis=0)
        y_demean = y - y_mean
        cov = np.sum(x_demean[:, None] * y_demean, axis=0)
        y_ss = np.sum(y_demean ** 2, axis=0)
        denom = np.sqrt(x_ss * y_ss)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 1e-12, cov / denom, 0.0)
        out[i] = np.maximum(corr, 0.0) ** 2

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def compute_indicators(fields: Dict[str, pd.DataFrame], bench_close: pd.Series) -> Dict[str, pd.DataFrame]:
    close = fields["Close"]
    high = fields["High"]
    low = fields["Low"]
    vol = fields["Volume"]

    rets = close.pct_change()
    vol_20 = rets.rolling(20).std() * np.sqrt(252)
    vol_63 = rets.rolling(63).std() * np.sqrt(252)
    vol_126 = rets.rolling(126).std() * np.sqrt(252)

    # Sleeve A: Skip-month risk-adjusted momentum * trend smoothness (R^2)
    ret_63_skip = close.shift(10) / close.shift(63) - 1.0
    ret_126_skip = close.shift(21) / close.shift(126) - 1.0
    raw_mom = 0.5 * (ret_63_skip / vol_63.replace(0, np.nan)) + 0.5 * (ret_126_skip / vol_126.replace(0, np.nan))
    r2_90 = rolling_log_r2(close, window=90)
    mom_score = raw_mom * r2_90

    # Sleeve B: Short-term liquidity mean reversion
    sma_200 = close.rolling(200).mean()
    sma_5 = close.rolling(5).mean()

    ret_3d = close.pct_change(3)
    vol_60_d = rets.rolling(60).std()
    z_3d = ret_3d / (vol_60_d * np.sqrt(3)).replace(0, np.nan)

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_2 = 100.0 - (100.0 / (1.0 + rs))

    rvol_20 = vol / vol.rolling(20).mean().replace(0, np.nan)

    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    atr_14 = tr.rolling(14).mean()

    bench_sma_200 = bench_close.rolling(200).mean()

    return {
        "vol_20": vol_20,
        "mom_score": mom_score,
        "sma_200": sma_200,
        "sma_5": sma_5,
        "z_3d": z_3d,
        "rsi_2": rsi_2,
        "rvol_20": rvol_20,
        "atr_14": atr_14,
        "bench_regime_on": (bench_close > bench_sma_200),
    }


def run_backtest(
    fields: Dict[str, pd.DataFrame],
    ind: Dict[str, pd.DataFrame],
    start_idx: int,
    initial_capital: float = 500_000.0,
    cost_per_side: float = 0.0022,
    enable_sleeve_b: bool = True,
    enable_vol_target: bool = True,
    target_vol: float = 0.14,
    sleeve_a_slots: int = 8,
    sleeve_b_slots: int = 3,
    sector_cap: float = 0.30,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    opens = fields["Open"]
    highs = fields["High"]
    lows = fields["Low"]
    closes = fields["Close"]
    dates = closes.index

    cash = initial_capital
    positions: Dict[str, Position] = {}
    equity_curve = []
    trades = []
    port_rets: List[float] = []
    total_costs = 0.0
    prev_equity = initial_capital

    sleeve_a_budget = 0.70 if enable_sleeve_b else 1.00
    sleeve_b_budget = 0.30 if enable_sleeve_b else 0.00
    hysteresis_rank = int(round(sleeve_a_slots * 2.5))

    for i in range(start_idx, len(dates)):
        dt = dates[i]
        sig_idx = i - 1  # Strictly prior-day close signals -> zero lookahead

        # 1. Dynamic Portfolio Volatility Targeting
        vol_scale = 1.0
        if enable_vol_target and len(port_rets) >= 30:
            v10 = float(np.std(port_rets[-10:], ddof=1) * np.sqrt(252))
            v30 = float(np.std(port_rets[-30:], ddof=1) * np.sqrt(252))
            realized_vol = max(v10, v30)
            if realized_vol > 1e-6:
                vol_scale = min(1.0, target_vol / realized_vol)

        # Current mark-to-market equity at today's open for sizing
        open_equity = cash + sum(
            pos.shares * float(opens.iloc[i][t])
            for t, pos in positions.items()
            if pd.notna(opens.iloc[i][t])
        )

        # 2. Check Sleeve B Exits (5-DMA close or 5-day time stop, executed at Open)
        for t in list(positions.keys()):
            pos = positions[t]
            if pos.sleeve != "B":
                continue
            prev_c = float(closes.iloc[sig_idx][t])
            prev_sma5 = float(ind["sma_5"].iloc[sig_idx][t])
            days_held = i - pos.entry_idx
            if (pd.notna(prev_sma5) and prev_c > prev_sma5) or days_held >= 5:
                fill = float(opens.iloc[i][t])
                proceeds = pos.shares * fill
                cost = proceeds * cost_per_side
                cash += proceeds - cost
                total_costs += cost
                trades.append({
                    "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                    "sleeve": "B", "shares": pos.shares, "entry": pos.entry_price,
                    "exit": fill, "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                    "reason": "SMA5_OR_TIME",
                })
                del positions[t]

        # 3. Weekly Rebalance for Sleeve A (every 5 trading days)
        regime_on = bool(ind["bench_regime_on"].iloc[sig_idx])
        if (i - start_idx) % 5 == 0:
            scores = ind["mom_score"].iloc[sig_idx].dropna()
            scores = scores[scores > 0].sort_values(ascending=False)
            ranks = {t: r + 1 for r, t in enumerate(scores.index)}

            # Exit Sleeve A positions that broke hysteresis rank or lost positive score
            for t in list(positions.keys()):
                pos = positions[t]
                if pos.sleeve != "A":
                    continue
                if t not in ranks or ranks[t] > hysteresis_rank:
                    fill = float(opens.iloc[i][t])
                    proceeds = pos.shares * fill
                    cost = proceeds * cost_per_side
                    cash += proceeds - cost
                    total_costs += cost
                    trades.append({
                        "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                        "sleeve": "A", "shares": pos.shares, "entry": pos.entry_price,
                        "exit": fill, "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                        "reason": "RANK_EXIT",
                    })
                    del positions[t]

            # Enter new Sleeve A positions if macro regime is ON
            if regime_on:
                held_a = [t for t, p in positions.items() if p.sleeve == "A"]
                target_a_list = list(held_a)

                # Sector exposure tracking by slot count proxy (enforced strictly during sizing)
                sector_counts: Dict[str, int] = {}
                for t in target_a_list:
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1
                max_sector_slots = max(1, int(np.floor(sleeve_a_slots * sector_cap)))

                for t in scores.index:
                    if len(target_a_list) >= sleeve_a_slots:
                        break
                    if t in positions:
                        continue
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    if sector_counts.get(sec, 0) >= max_sector_slots:
                        continue
                    v20 = ind["vol_20"].iloc[sig_idx][t]
                    if pd.isna(v20) or v20 <= 0.05:
                        continue
                    target_a_list.append(t)
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1

                # Inverse-volatility weights across Sleeve A
                new_entries = [t for t in target_a_list if t not in positions]
                if new_entries:
                    inv_vols = {t: 1.0 / float(ind["vol_20"].iloc[sig_idx][t]) for t in target_a_list}
                    total_inv = sum(inv_vols.values())
                    sleeve_a_capital = open_equity * sleeve_a_budget * vol_scale

                    for t in new_entries:
                        fill = float(opens.iloc[i][t])
                        if pd.isna(fill) or fill <= 0:
                            continue
                        alloc = sleeve_a_capital * (inv_vols[t] / total_inv)
                        max_affordable = cash / (1.0 + cost_per_side)
                        alloc = min(alloc, max_affordable)
                        shares = int(alloc // fill)
                        if shares <= 0:
                            continue
                        notional = shares * fill
                        cost = notional * cost_per_side
                        cash -= notional + cost
                        total_costs += cost
                        atr = float(ind["atr_14"].iloc[sig_idx][t])
                        stop_px = fill - 3.5 * atr if pd.notna(atr) else fill * 0.85
                        positions[t] = Position(t, "A", shares, fill, i, stop_px)

        # 4. Daily Scan for Sleeve B (Short-Term Liquidity Mean Reversion)
        if enable_sleeve_b:
            held_b = [t for t, p in positions.items() if p.sleeve == "B"]
            free_b_slots = sleeve_b_slots - len(held_b)
            if free_b_slots > 0:
                c_prev = closes.iloc[sig_idx]
                sma200_prev = ind["sma_200"].iloc[sig_idx]
                z_prev = ind["z_3d"].iloc[sig_idx]
                rsi_prev = ind["rsi_2"].iloc[sig_idx]
                rvol_prev = ind["rvol_20"].iloc[sig_idx]

                cond = (
                    (c_prev > sma200_prev)
                    & ((z_prev < -2.0) | (rsi_prev < 10.0))
                    & (rvol_prev > 1.5)
                )
                candidates = z_prev[cond].dropna().sort_values(ascending=True)
                candidates = [t for t in candidates.index if t not in positions][:free_b_slots]

                if candidates:
                    sleeve_b_capital = open_equity * sleeve_b_budget * vol_scale
                    slot_alloc = sleeve_b_capital / sleeve_b_slots
                    for t in candidates:
                        fill = float(opens.iloc[i][t])
                        if pd.isna(fill) or fill <= 0:
                            continue
                        alloc = min(slot_alloc,
