#!/usr/bin/env python3
"""
Daily EOD / Pre-Market Paper-Trading Scanner (NIFTY 500):
  - Applies 4 independent dimensions (Trend, Momentum/RSI, Breakout/RVOL, ATR).
  - Prints Angel One-style Entry / Target / SL / Why cards + ATR-normalized stops.
  - Appends unique daily calls to paper_calls_log.csv.
  - Sends formatted Telegram alerts if TELEGRAM_BOT_TOKEN and TELEGRAM_ID are set.
"""

import argparse
import html
import os
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


def compute_latest_metrics(df: pd.DataFrame) -> Optional[dict]:
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return None
    df = df[needed].dropna()
    if len(df) < 210:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    sma200 = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rsi14 = 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss.replace(0.0, np.nan))))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    high20_prev = high.shift(1).rolling(20).max()
    vol20 = vol.rolling(20).mean()
    rvol = vol / vol20.replace(0.0, np.nan)
    roc21 = close.pct_change(21)

    c = float(close.iloc[-1])
    e20, e50, s200 = float(ema20.iloc[-1]), float(ema50.iloc[-1]), float(sma200.iloc[-1])
    r_now, r_5d = float(rsi14.iloc[-1]), float(rsi14.iloc[-6])
    m_now, ms_now = float(macd.iloc[-1]), float(macd_sig.iloc[-1])
    atr = float(atr14.iloc[-1])
    h20 = float(high20_prev.iloc[-1])
    rv = float(rvol.iloc[-1])
    roc = float(roc21.iloc[-1])
    ext20 = (c / e20) - 1.0

    passed = (
        (c > e20 > e50 > s200)
        and (55.0 <= r_now <= 70.0)
        and (r_now > r_5d)
        and (m_now > ms_now)
        and (m_now > 0.0)
        and (c >= h20 * 0.995)
        and (rv >= 1.5)
        and (ext20 <= 0.15)
        and (atr > 0.0)
    )
    if not passed:
        return None

    # Broker-call clone bracket (-3.3% SL / +6.0% Target)
    entry_lo = round(c * 0.997, 2)
    entry_hi = round(c * 1.003, 2)
    clone_tgt = round(c * 1.060, 2)
    clone_sl = round(c * 0.967, 2)
    clone_sl_atr = round((c - clone_sl) / atr, 2)

    # ATR-normalized bracket (1.5x ATR initial SL, 2.5x ATR trail)
    atr_sl = round(c - 1.5 * atr, 2)
    atr_sl_pct = round(((c - atr_sl) / c) * 100.0, 2)

    reasons = [
        f"20D breakout (RVOL {rv:.1f}x)",
        "Stacked MAs (>20E/50E/200S)",
        f"RSI {r_now:.1f} rising (+{r_now - r_5d:.1f} vs 5D)",
        "MACD > Signal > 0",
    ]

    return {
        "Date": str(df.index[-1].date()),
        "Close": round(c, 2),
        "Entry_Zone": f"{entry_lo} - {entry_hi}",
        "Clone_Target": clone_tgt,
        "Clone_SL": clone_sl,
        "Clone_SL_xATR": clone_sl_atr,
        "ATR14": round(atr, 2),
        "ATR_Init_SL": atr_sl,
        "ATR_SL_Pct": atr_sl_pct,
        "RVOL": round(rv, 2),
        "RSI14": round(r_now, 1),
        "ROC21_Pct": round(roc * 100.0, 1),
        "Score": round(min(rv, 5.0) * max(roc, 0.0), 4),
        "Why": "; ".join(reasons),
    }


def check_nifty_regime() -> Tuple[bool, float, float]:
    nb = yf.download("NIFTYBEES.NS", period="14mo", auto_adjust=True, progress=False)
    if isinstance(nb.columns, pd.MultiIndex):
        nb.columns = nb.columns.get_level_values(0)
    close = nb["Close"].dropna()
    sma200 = close.rolling(200).mean()
    c, s = float(close.iloc[-1]), float(sma200.iloc[-1])
    return (c > s), round(c, 2), round(s, 2)


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_ID")
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Split cleanly under Telegram's 4096-char limit
    max_len = 3800
    chunks = []
    cur = ""
    for block in text.split("\n\n"):
        candidate = f"{cur}\n\n{block}" if cur else block
        if len(candidate) > max_len:
            if cur:
                chunks.append(cur)
            cur = block
        else:
            cur = candidate
    if cur:
        chunks.append(cur)

    for chunk in chunks:
        try:
            resp = requests.post(
                url,
                json={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"},
                timeout=15,
            )
            resp.raise_for_status()
        except Exception as exc:
            print(f"Telegram alert failed: {exc}")


def format_card_html(row: dict) -> str:
    warn = " [TIGHT &lt;1x ATR]" if row["Clone_SL_xATR"] < 1.0 else ""
    sym = html.escape(str(row["Symbol"]))
    why = html.escape(str(row["Why"]))
    return (
        f"<b>{sym}</b> (NSE CASH) | LTP: Rs {row['Close']}\n"
        f"Entry Zone: Rs {row['Entry_Zone']}\n"
        f"Clone Call: Target Rs {row['Clone_Target']} (+6.0%) | SL Rs {row['Clone_SL']} (-3.3%, {row['Clone_SL_xATR']}x ATR{warn})\n"
        f"ATR Variant: Init SL Rs {row['ATR_Init_SL']} (-{row['ATR_SL_Pct']}%, 1.5x ATR) | Trail 2.5x ATR (Rs {round(2.5 * row['ATR14'], 2)})\n"
        f"Why: {why}"
    )


def load_symbols(symbols_csv: Optional[str]) -> List[str]:
    if symbols_csv and os.path.isfile(symbols_csv):
        sdf = pd.read_csv(symbols_csv)
        sym_col = next((c for c in sdf.columns if "symbol" in c.lower()), sdf.columns[0])
        return [str(s).strip().upper() for s in sdf[sym_col].dropna().unique()]
    print(f"Warning: {symbols_csv} not found; falling back to sample universe.")
    return [
        "ENGINERSIN", "UNIPARTS", "RELIANCE", "TCS", "INFY", "HDFCBANK",
        "ICICIBANK", "SBIN", "LT", "BHARTIARTL", "BEL", "HAL", "TRENT",
        "CUMMINSIND", "DIXON", "POLYCAB", "CGPOWER", "SIEMENS", "ABB", "BHEL",
    ]


def main():
    parser = argparse.ArgumentParser(description="Daily Paper-Trading Breakout Scanner.")
    parser.add_argument("--symbols-csv", type=str, default="ind_nifty500list.csv")
    parser.add_argument("--top", type=int, default=10, help="Max calls to output")
    parser.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size")
    parser.add_argument("--log-csv", type=str, default="paper_calls_log.csv")
    args = parser.parse_args()

    regime_on, nb_close, nb_sma200 = check_nifty_regime()
    regime_str = f"REGIME: {'ON' if regime_on else 'OFF'} (NIFTYBEES {nb_close} vs SMA200 {nb_sma200})"
    print(regime_str)

    symbols = load_symbols(args.symbols_csv)
    hits: List[dict] = []

    for i in range(0, len(symbols), args.chunk_size):
        batch = symbols[i : i + args.chunk_size]
        tickers = [s if s.endswith(".NS") else f"{s}.NS" for s in batch]
        raw_all = yf.download(
            tickers,
            period="14mo",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw_all is None or raw_all.empty:
            continue
        for s, t in zip(batch, tickers):
            try:
                if isinstance(raw_all.columns, pd.MultiIndex) and t in raw_all.columns.get_level_values(0):
                    sub = raw_all[t]
                elif len(batch) == 1:
                    sub = raw_all
                else:
                    continue
                m = compute_latest_metrics(sub)
                if m is not None:
                    m["Symbol"] = s
                    m["Regime_ON"] = regime_on
                    hits.append(m)
            except Exception:
                continue

    hits.sort(key=lambda x: x["Score"], reverse=True)
    top_hits = hits[: args.top]

    if not top_hits:
        msg = f"<b>Paper Scanner ({datetime.now().strftime('%Y-%m-%d')})</b>: 0 setups.\n{html.escape(regime_str)}"
        print(msg)
        send_telegram(msg)
        return

    cards = [format_card_html(r) for r in top_hits]
    header = (
        f"<b>Paper Scanner ({top_hits[0]['Date']}) | {len(top_hits)} Calls</b>\n"
        f"{html.escape(regime_str)}"
    )
    full_msg = header + "\n\n" + "\n\n".join(cards)
    print(full_msg)
    send_telegram(full_msg)

    new_df = pd.DataFrame(top_hits)
    if os.path.isfile(args.log_csv):
        old_df = pd.read_csv(args.log_csv)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["Date", "Symbol"], keep="last")
    else:
        combined = new_df
    combined.to_csv(args.log_csv, index=False)
    print(f"Logged {len(new_df)} calls to {args.log_csv}.")


if __name__ == "__main__":
    main()
