"""
validate_etf_rotation.py
Causal Multi-Year Tactical ETF Core-Rotation Validator (NSE / Angel One SmartAPI).

Universe (Zero Constituent Survivorship Bias):
  - Risk Assets : NIFTYBEES, JUNIORBEES, MID150BEES, GOLDBEES
  - Defensive   : LIQUIDCASE (back-spliced using historical 2020-2023 RBI overnight rates
                  prior to its 2024-01-24 NSE listing)

Guarantees:
  1. Never backfills pre-listing risk ETFs (stays NaN until listed + 200d warmup).
  2. Resolves ETF tokens via bare-symbol SmartAPI searchScrip.
  3. Strict causal EOD signal -> Day T+1 execution with rank-buffer hysteresis,
     optional drift-band vs no-drift-trim modes, SEBI 80/20 T+1 settlement + Day T+2 sweep,
     and 0.15%/side slippage (enforced identically on BENCH_EW_4ETF).
  4. Accurate 2026 NSE ETF fees + FY-end annual tax settlement (Sec 70/74 loss set-off &
     carry-forward), paired with an exact zero-tax shadow pass for true compounding PreCAGR%.
  5. Full-history warmup + eval Data Hygiene forensics, FY-by-FY tax breakdown, and
     side-by-side Day T+1 OPEN vs Day T+1 CLOSE fill comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    import pyotp
    from SmartApi.smartConnect import SmartConnect
except ImportError:
    pyotp = None
    SmartConnect = None


IST = ZoneInfo("Asia/Kolkata")

RISK_ETFS = ["NIFTYBEES", "JUNIORBEES", "MID150BEES", "GOLDBEES"]
DEFENSIVE_ETF = "LIQUIDCASE"
ALL_ETFS = RISK_ETFS + [DEFENSIVE_ETF]
EQUITY_ETFS = {"NIFTYBEES", "JUNIORBEES", "MID150BEES"}

# Historical RBI overnight / TREPS proxy rates prior to LIQUIDCASE's 2024-01-24 NSE listing
PRE_LISTING_OVERNIGHT_RATES: Dict[int, float] = {
    2018: 0.060,
    2019: 0.054,
    2020: 0.034,
    2021: 0.034,
    2022: 0.048,
    2023: 0.065,
    2024: 0.065,
}


# =============================================================================
# 1. CONFIGURATION & DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class RotationConfig:
    name: str = "01_DUAL_MOM_TOP2_M"
    mode: str = "DUAL_MOM"              # "DUAL_MOM", "RISK_ADJ_MOM", "STATIC"
    rebalance_freq: str = "M"           # "W" (weekly), "M" (monthly), "Y" (annual for static)
    top_n: int = 2                      # Number of risk ETF slots (1 or 2)
    rank_buffer: int = 0                # Keep held ETF if still in top (top_n + rank_buffer)
    require_above_200dma: bool = True   # Absolute trend filter: Close > 200-DMA
    require_beat_cash: bool = True      # Absolute momentum filter: 6M return > LIQUIDCASE 6M return
    drift_band_pct: float = 0.05        # Rebalance held slot if weight drift > drift_band_pct
    rebalance_existing_drift: bool = True  # False = only trade on actual ETF / target-weight changes
    static_weights: Tuple[Tuple[str, float], ...] = ()

    starting_capital: float = 100_000.0
    slippage_pct_per_side: float = 0.0015  # 0.15% per side (conservative ETF spread)
    slab_tax_rate: float = 0.20            # Marginal income slab rate for Gold STCG & LIQUIDCASE


@dataclass
class TaxLot:
    symbol: str
    buy_date: str
    qty: int
    unit_cost: float


@dataclass
class EtfTradeLog:
    strategy: str
    fill_mode: str
    symbol: str
    side: str
    trade_date: str
    qty: int
    price: float
    gross_value: float
    charges_inr: float
    realized_pnl: float
    hold_days: int
    reason: str


# =============================================================================
# 2. 2026 ANGEL ONE NSE ETF CHARGES & FY-END TAX SETTLEMENT (SEC 70/74)
# =============================================================================

def calc_etf_buy_charges(symbol: str, buy_val: float) -> float:
    """2026 NSE ETF delivery buy charges (0% STT on all ETFs; 0.015% stamp duty)."""
    if buy_val <= 0:
        return 0.0
    brokerage = max(5.0, min(20.0, 0.001 * buy_val))
    exch_txn = 0.0000307 * buy_val
    sebi = (10.0 / 1e7) * buy_val
    stamp = 0.00015 * buy_val
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + exch_txn + sebi + stamp + gst, 2)


def calc_etf_sell_charges(symbol: str, sell_val: float, is_overnight: bool = True) -> float:
    """2026 NSE ETF delivery sell charges (0.001% STT on equity ETFs; 0% STT on Gold/Liquid)."""
    if sell_val <= 0:
        return 0.0
    brokerage = max(5.0, min(20.0, 0.001 * sell_val))
    stt_rate = 0.00001 if (symbol in EQUITY_ETFS and is_overnight) else (
        0.00025 if (symbol in EQUITY_ETFS and not is_overnight) else 0.0
    )
    stt = stt_rate * sell_val
    exch_txn = 0.0000307 * sell_val
    sebi = (10.0 / 1e7) * sell_val
    dp = 20.0 if is_overnight else 0.0
    gst = 0.18 * (brokerage + exch_txn + sebi + dp)
    return round(brokerage + stt + exch_txn + sebi + dp + gst, 2)


def fiscal_year_key(dt_str: str) -> str:
    d = datetime.strptime(dt_str, "%Y-%m-%d").date()
    start_yr = d.year if d.month >= 4 else d.year - 1
    return f"FY{str(start_yr)[-2:]}-{str(start_yr + 1)[-2:]}"


class AnnualTaxLedger:
    """
    Tracks realized ETF gains/losses per FY with Indian Sec 70/74 set-off & carry-forward:
      - STCL offsets STCG (incl. Gold STCG & LIQUIDCASE Sec 50AA) and LTCG.
      - LTCL offsets LTCG only.
      - Unabsorbed STCL / LTCL carry forward to subsequent FYs.
      - Equity LTCG gets Rs 1.25L annual exemption (Sec 112A); Gold LTCG is 12.5% without exemption.
    """

    def __init__(self, slab_tax_rate: float = 0.20) -> None:
        self.slab_tax_rate = slab_tax_rate
        self.cf_stcl: float = 0.0
        self.cf_ltcl: float = 0.0
        self.fy_eq_st: float = 0.0
        self.fy_eq_lt: float = 0.0
        self.fy_gold_st: float = 0.0
        self.fy_gold_lt: float = 0.0
        self.fy_liq_st: float = 0.0
        self.total_tax_paid: float = 0.0
        self.fy_tax_history: Dict[str, float] = {}

    def record_realized(self, symbol: str, gain: float, hold_days: int) -> None:
        is_lt = hold_days > 365
        if symbol in EQUITY_ETFS:
            if is_lt:
                self.fy_eq_lt += gain
            else:
                self.fy_eq_st += gain
        elif symbol == "GOLDBEES":
            if is_lt:
                self.fy_gold_lt += gain
            else:
                self.fy_gold_st += gain
        else:
            self.fy_liq_st += gain

    def settle_fy(self, fy_label: Optional[str] = None) -> float:
        st_pool = self.fy_eq_st + self.fy_gold_st + self.fy_liq_st - self.cf_stcl
        lt_pool = self.fy_eq_lt + self.fy_gold_lt - self.cf_ltcl

        new_cf_stcl = 0.0
        new_cf_ltcl = 0.0

        if st_pool < 0:
            if lt_pool > 0:
                offset = min(abs(st_pool), lt_pool)
                st_pool += offset
                lt_pool -= offset
            if st_pool < 0:
                new_cf_stcl = abs(st_pool)
                st_pool = 0.0

        if lt_pool < 0:
            new_cf_ltcl = abs(lt_pool)
            lt_pool = 0.0

        tax_st = 0.0
        if st_pool > 0:
            pos_eq_st = max(0.0, self.fy_eq_st)
            pos_slab_st = max(0.0, self.fy_gold_st) + max(0.0, self.fy_liq_st)
            tot_pos_st = pos_eq_st + pos_slab_st
            if tot_pos_st > 0:
                eq_share = st_pool * (pos_eq_st / tot_pos_st)
                slab_share = st_pool * (pos_slab_st / tot_pos_st)
                tax_st = 0.20 * eq_share + self.slab_tax_rate * slab_share
            else:
                tax_st = 0.20 * st_pool

        tax_lt = 0.0
        if lt_pool > 0:
            pos_eq_lt = max(0.0, self.fy_eq_lt)
            pos_gold_lt = max(0.0, self.fy_gold_lt)
            tot_pos_lt = pos_eq_lt + pos_gold_lt
            if tot_pos_lt > 0:
                eq_lt_share = lt_pool * (pos_eq_lt / tot_pos_lt)
                gold_lt_share = lt_pool * (pos_gold_lt / tot_pos_lt)
                taxable_eq_lt = max(0.0, eq_lt_share - 125_000.0)
                tax_lt = 0.125 * (taxable_eq_lt + gold_lt_share)
            else:
                tax_lt = 0.125 * lt_pool

        net_tax = round(tax_st + tax_lt, 2)
        self.cf_stcl = new_cf_stcl
        self.cf_ltcl = new_cf_ltcl
        self.fy_eq_st = self.fy_eq_lt = self.fy_gold_st = self.fy_gold_lt = self.fy_liq_st = 0.0
        self.total_tax_paid += net_tax
        if fy_label:
            self.fy_tax_history[fy_label] = round(self.fy_tax_history.get(fy_label, 0.0) + net_tax, 1)
        return net_tax

    def estimate_unrealized_tax(
        self,
        lots: Dict[str, List[TaxLot]],
        close_map: Dict[str, float],
        dt: str,
        slip: float,
    ) -> float:
        sim = AnnualTaxLedger(self.slab_tax_rate)
        sim.cf_stcl = self.cf_stcl
        sim.cf_ltcl = self.cf_ltcl
        sim.fy_eq_st = self.fy_eq_st
        sim.fy_eq_lt = self.fy_eq_lt
        sim.fy_gold_st = self.fy_gold_st
        sim.fy_gold_lt = self.fy_gold_lt
        sim.fy_liq_st = self.fy_liq_st
        d_now = datetime.strptime(dt, "%Y-%m-%d").date()

        for sym, sym_lots in lots.items():
            cl = close_map.get(sym)
            if cl is None or pd.isna(cl):
                continue
            for lot in sym_lots:
                gain = (cl * (1.0 - slip) - lot.unit_cost) * lot.qty
                h_days = (d_now - datetime.strptime(lot.buy_date, "%Y-%m-%d").date()).days
                sim.record_realized(sym, gain, h_days)
        return sim.settle_fy()


# =============================================================================
# 3. SMARTAPI TOKEN RESOLUTION & DAILY CACHE SYNC
# =============================================================================

def last_closed_session_date_ist(now_ist: Optional[datetime] = None) -> date:
    now = now_ist or datetime.now(IST)
    target = now.date()
    if target.weekday() < 5 and (now.hour, now.minute) < (15, 45):
        target -= timedelta(days=1)
    while target.weekday() >= 5:
        target -= timedelta(days=1)
    return target


def response_ok(resp: dict | None) -> bool:
    return bool(resp and (resp.get("status") or resp.get("success")))


def login_smartapi() -> SmartConnect:
    if SmartConnect is None or pyotp is None:
        raise RuntimeError("Install smartapi-python, pyotp, logzero, websocket-client or use --offline-cache.")

    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = (os.environ.get("ANGEL_CLIENT_ID") or os.environ.get("ANGEL_CLIENT_CODE") or "").strip()
    mpin = (os.environ.get("ANGEL_MPIN") or os.environ.get("ANGEL_PIN") or "").strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].replace(" ", "").strip()
    if not client_id or not mpin:
        raise RuntimeError("Missing ANGEL_CLIENT_ID / ANGEL_MPIN environment variables.")

    obj = SmartConnect(api_key=api_key)
    last_err = None
    for attempt in range(1, 4):
        try:
            totp = pyotp.TOTP(totp_secret).now()
            res = obj.generateSession(client_id, mpin, totp)
            if response_ok(res):
                return obj
            last_err = res
        except Exception as exc:
            last_err = exc
        time.sleep(2 * attempt)
    raise RuntimeError(f"SmartAPI login failed: {last_err}")


def resolve_etf_tokens(
    symbols: List[str],
    cache_dir: Path,
    baseline_csv: Path,
    smart: Optional[SmartConnect],
    offline_cache: bool,
) -> Tuple[Dict[str, str], Optional[SmartConnect]]:
    token_file = cache_dir / "etf_tokens.json"
    tokens: Dict[str, str] = json.loads(token_file.read_text(encoding="utf-8")) if token_file.exists() else {}

    if baseline_csv.exists():
        bdf = pd.read_csv(baseline_csv, dtype={"token": str})
        for _, r in bdf.iterrows():
            s = str(r.get("symbol", "")).strip().upper()
            t = str(r.get("token", "")).strip()
            if s in symbols and t and s not in tokens:
                tokens[s] = t

    missing = [s for s in symbols if s not in tokens]
    if missing and offline_cache:
        raise RuntimeError(f"Missing cached ETF tokens for {missing} in --offline-cache mode.")

    updated = False
    for sym in missing:
        if smart is None:
            smart = login_smartapi()
        target_eq = f"{sym}-EQ"
        found_tok = None
        for attempt in range(1, 4):
            time.sleep(0.6)
            try:
                res = smart.searchScrip("NSE", sym)
                if response_ok(res) and res.get("data"):
                    for item in res["data"]:
                        tsym = str(item.get("tradingsymbol", "")).strip().upper()
                        exch = str(item.get("exchange", "")).strip().upper()
                        if exch == "NSE" and (tsym == target_eq or tsym == sym):
                            found_tok = str(item["symboltoken"]).strip()
                            break
                if found_tok:
                    break
            except Exception as exc:
                print(f"  [Warn] searchScrip {sym} attempt {attempt}: {exc}")
                time.sleep(1.5)
        if not found_tok:
            raise RuntimeError(f"Could not resolve NSE symboltoken for {sym} via SmartAPI.")
        tokens[sym] = found_tok
        updated = True
        print(f"  Resolved {sym} -> token {found_tok}")

    if updated:
        token_file.write_text(json.dumps(tokens, indent=2, sort_keys=True), encoding="utf-8")

    return tokens, smart


def fetch_daily_range_smartapi(
    smart: SmartConnect,
    symbol: str,
    token: str,
    start_d: date,
    end_d: date,
    chunk_days: int = 1800,
    min_delay_sec: float = 1.60,
) -> Tuple[pd.DataFrame, SmartConnect, bool]:
    all_rows: List[list] = []
    cursor = start_d
    all_chunks_ok = True

    while cursor <= end_d:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "ONE_DAY",
            "fromdate": f"{cursor.strftime('%Y-%m-%d')} 09:15",
            "todate": f"{chunk_end.strftime('%Y-%m-%d')} 15:30",
        }
        chunk_ok = False
        backoff = 5.0
        for attempt in range(1, 6):
            time.sleep(min_delay_sec)
            try:
                res = smart.getCandleData(params)
                if response_ok(res):
                    if res.get("data"):
                        all_rows.extend(res["data"])
                    chunk_ok = True
                    break
                msg = str(res)
                if "AB1021" in msg or "access rate" in msg.lower() or "403" in msg:
                    time.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)
                    continue
                if "AG8001" in msg or "AG8002" in msg or "AB1010" in msg:
                    smart = login_smartapi()
                    continue
                print(f"  [API-Err] {symbol} {cursor}..{chunk_end}: {msg[:120]}")
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 20.0)
            except Exception as exc:
                print(f"  [Warn] {symbol} {cursor}..{chunk_end} attempt {attempt}: {exc}")
                time.sleep(3.0)

        if not chunk_ok:
            all_chunks_ok = False
        cursor = chunk_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]), smart, all_chunks_ok

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df = df[["date", "open", "high", "low", "close", "volume"]]
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= end_d.strftime("%Y-%m-%d")].reset_index(drop=True)
    return df, smart, all_chunks_ok


def load_or_fetch_etf_universe(
    symbols: List[str],
    cache_dir: Path,
    baseline_csv: Path,
    eval_years: int,
    offline_cache: bool = False,
) -> Dict[str, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta_etf.json"
    meta: Dict[str, Dict[str, str]] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    end_d = last_closed_session_date_ist()
    start_d = end_d - timedelta(days=eval_years * 365 + 320)
    req_from_str = start_d.strftime("%Y-%m-%d")
    req_to_str = end_d.strftime("%Y-%m-%d")
    print(f"IST ETF daily window: {req_from_str} -> {req_to_str} (offline_cache={offline_cache})")

    smart: Optional[SmartConnect] = None
    tokens, smart = resolve_etf_tokens(symbols, cache_dir, baseline_csv, smart, offline_cache)
    data_map: Dict[str, pd.DataFrame] = {}

    for sym in symbols:
        tok = tokens[sym]
        csv_path = cache_dir / f"{sym}_{tok}_1d.csv"
        existing_df = pd.read_csv(csv_path, dtype={"date": str}) if csv_path.exists() else pd.DataFrame()
        if not existing_df.empty:
            existing_df = existing_df[existing_df["date"] <= req_to_str].reset_index(drop=True)

        if offline_cache:
            if existing_df.empty:
                raise RuntimeError(f"No cached CSV for {sym} in --offline-cache mode.")
            data_map[sym] = existing_df
            print(f"  Cached {sym}: {len(existing_df)} bars ({existing_df['date'].iloc[0]} -> {existing_df['date'].iloc[-1]})")
            continue

        sym_meta = meta.get(sym, {})
        cached_from = sym_meta.get("fetched_from")
        cached_to = sym_meta.get("fetched_to")
        ranges_to_fetch: List[Tuple[date, date]] = []

        if existing_df.empty or not cached_from or not cached_to:
            ranges_to_fetch.append((start_d, end_d))
        else:
            c_from_d = datetime.strptime(cached_from, "%Y-%m-%d").date()
            c_to_d = datetime.strptime(cached_to, "%Y-%m-%d").date()
            if start_d < c_from_d:
                ranges_to_fetch.append((start_d, c_from_d - timedelta(days=1)))
            if end_d > c_to_d:
                ranges_to_fetch.append((c_to_d + timedelta(days=1), end_d))

        if ranges_to_fetch:
            if smart is None:
                smart = login_smartapi()
            pieces = [existing_df] if not existing_df.empty else []
            all_ok = True
            for r_start, r_end in ranges_to_fetch:
                if r_start > r_end:
                    continue
                new_df, smart, ok = fetch_daily_range_smartapi(smart, sym, tok, r_start, r_end)
                if not new_df.empty:
                    pieces.append(new_df)
                if not ok:
                    all_ok = False
            if pieces:
                merged = (
                    pd.concat(pieces, ignore_index=True)
                    .drop_duplicates(subset=["date"])
                    .sort_values("date")
                    .reset_index(drop=True)
                )
                merged = merged[merged["date"] <= req_to_str].reset_index(drop=True)
                merged.to_csv(csv_path, index=False)
                existing_df = merged
            if all_ok:
                meta[sym] = {
                    "token": tok,
                    "fetched_from": min(req_from_str, cached_from) if cached_from else req_from_str,
                    "fetched_to": max(req_to_str, cached_to) if cached_to else req_to_str,
                }
                meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

        if existing_df.empty:
            raise RuntimeError(f"Failed to load daily candles for {sym}.")
        data_map[sym] = existing_df
        print(f"  Loaded {sym}: {len(existing_df)} bars ({existing_df['date'].iloc[0]} -> {existing_df['date'].iloc[-1]})")

    return data_map


# =============================================================================
# 4. PANEL ALIGNMENT, FULL-HISTORY HYGIENE FORENSICS & INDICATORS
# =============================================================================

def prepare_etf_panels(
    raw_data: Dict[str, pd.DataFrame],
    eval_years: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], List[str], Dict[str, pd.Series]]:
    master_dates = sorted(raw_data["NIFTYBEES"]["date"].unique().tolist())

    open_cols: Dict[str, pd.Series] = {}
    close_cols: Dict[str, pd.Series] = {}
    native_masks: Dict[str, pd.Series] = {}

    for sym in ALL_ETFS:
        df = raw_data[sym].copy().sort_values("date").drop_duplicates(subset=["date"]).set_index("date")
        o = pd.to_numeric(df["open"], errors="coerce").reindex(master_dates)
        c = pd.to_numeric(df["close"], errors="coerce").reindex(master_dates)
        native_masks[sym] = o.notna() & c.notna()

        if sym == DEFENSIVE_ETF:
            first_valid = o.first_valid_index()
            if first_valid is None:
                o = pd.Series(100.0, index=master_dates)
                c = pd.Series(100.0, index=master_dates)
            else:
                first_idx = master_dates.index(first_valid)
                if first_idx > 0:
                    anchor_px = float(o.iloc[first_idx])
                    for idx in range(first_idx - 1, -1, -1):
                        yr = int(master_dates[idx][:4])
                        ann_rate = PRE_LISTING_OVERNIGHT_RATES.get(yr, 0.055)
                        daily_step = (1.0 + ann_rate) ** (1.0 / 252.0) - 1.0
                        anchor_px = anchor_px / (1.0 + daily_step)
                        o.iloc[idx] = round(anchor_px, 4)
                        c.iloc[idx] = round(anchor_px * (1.0 + daily_step), 4)
            o = o.ffill().bfill()
            c = c.ffill().bfill()
        else:
            o = o.ffill()
            c = c.ffill()

        open_cols[sym] = o
        close_cols[sym] = c

    open_df = pd.DataFrame(open_cols, index=master_dates)
    close_df = pd.DataFrame(close_cols, index=master_dates)

    ind_frames: Dict[str, pd.DataFrame] = {}
    for sym in ALL_ETFS:
        c = close_df[sym]
        ret1 = c.pct_change()
        ret63 = c / c.shift(63) - 1.0
        ret126 = c / c.shift(126) - 1.0
        vol63 = ret1.rolling(63, min_periods=40).std() * math.sqrt(252.0)
        sma200 = c.rolling(200, min_periods=200).mean()

        mom_score = 0.5 * ret63 + 0.5 * ret126
        risk_adj_score = ret126 / vol63.replace(0.0, np.nan)

        ind_frames[sym] = pd.DataFrame(
            {
                "close": c,
                "sma200": sma200,
                "ret63": ret63,
                "ret126": ret126,
                "vol63": vol63,
                "mom_score": mom_score,
                "risk_adj_score": risk_adj_score,
            },
            index=master_dates,
        )

    end_d = datetime.strptime(master_dates[-1], "%Y-%m-%d").date()
    start_cutoff = (end_d - timedelta(days=eval_years * 365)).strftime("%Y-%m-%d")
    eval_dates = [d for d in master_dates if d >= start_cutoff]
    warm_floor = master_dates[min(200, max(0, len(master_dates) - 60))]
    eval_dates = [d for d in eval_dates if d >= warm_floor]
    if len(eval_dates) < 60:
        raise RuntimeError(f"Only {len(eval_dates)} warmed evaluation days available.")

    return open_df, close_df, ind_frames, eval_dates, native_masks


def print_data_hygiene_forensics(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    eval_dates: List[str],
    native_masks: Dict[str, pd.Series],
) -> None:
    """Audits full-history (>25% warmup+eval) splits plus eval-window open/close jumps & MaxDD."""
    per_etf_rows: List[dict] = []
    full_split_flags: List[str] = []
    open_anoms: List[dict] = []
    close_anoms: List[dict] = []
    eval_set = set(eval_dates)

    for sym in ALL_ETFS:
        prev_c_all = close_df[sym].shift(1)
        open_gap_all = (open_df[sym] - prev_c_all) / prev_c_all
        close_ret_all = (close_df[sym] - prev_c_all) / prev_c_all

        for dt in open_df.index:
            og = open_gap_all.loc[dt]
            cr = close_ret_all.loc[dt]
            tag = "EVAL" if dt in eval_set else "WARM"
            if pd.notna(og) and abs(og) > 0.25:
                full_split_flags.append(f"{sym}@{dt}[{tag}:O{og*100:+.1f}%]")
            elif pd.notna(cr) and abs(cr) > 0.25:
                full_split_flags.append(f"{sym}@{dt}[{tag}:C{cr*100:+.1f}%]")

        o_ev = open_df.loc[eval_dates, sym]
        c_ev = close_df.loc[eval_dates, sym]
        pc_ev = prev_c_all.loc[eval_dates]
        nat_ev = native_masks[sym].loc[eval_dates]

        open_gap = (o_ev - pc_ev) / pc_ev
        close_ret = (c_ev - pc_ev) / pc_ev
        o2c_ret = (c_ev - o_ev) / o_ev

        og_gt5 = open_gap[open_gap.abs() > 0.05].dropna()
        cr_gt5 = close_ret[close_ret.abs() > 0.05].dropna()

        for dt, g in og_gt5.items():
            open_anoms.append(
                {
                    "Sym": sym,
                    "Date": dt,
                    "PrevC": round(float(pc_ev.loc[dt]), 2),
                    "Open": round(float(o_ev.loc[dt]), 2),
                    "Close": round(float(c_ev.loc[dt]), 2),
                    "OpenGap%": round(float(g) * 100.0, 1),
                    "O->C%": round(float(o2c_ret.loc[dt]) * 100.0, 1),
                }
            )
        for dt, r in cr_gt5.items():
            close_anoms.append(
                {
                    "Sym": sym,
                    "Date": dt,
                    "PrevC": round(float(pc_ev.loc[dt]), 2),
                    "Open": round(float(o_ev.loc[dt]), 2),
                    "Close": round(float(c_ev.loc[dt]), 2),
                    "CloseRet%": round(float(r) * 100.0, 1),
                }
            )

        c_valid = c_ev.dropna()
        if len(c_valid) >= 2:
            roll_max = c_valid.cummax()
            dd_series = c_valid / roll_max - 1.0
            trough_dt = str(dd_series.idxmin())
            max_dd_pct = round(float(dd_series.loc[trough_dt]) * 100.0, 1)
            peak_slice = c_valid.loc[:trough_dt]
            peak_dt = str(peak_slice.idxmax())
            peak_px = round(float(peak_slice.loc[peak_dt]), 2)
            trough_px = round(float(c_valid.loc[trough_dt]), 2)
            dd_desc = f"{peak_dt}({peak_px})->{trough_dt}({trough_px})"
        else:
            max_dd_pct = 0.0
            dd_desc = "N/A"

        missing_cnt = int((~nat_ev).sum()) if sym != DEFENSIVE_ETF else 0
        per_etf_rows.append(
            {
                "ETF": sym,
                "MissBars": missing_cnt,
                "Open>5%": len(og_gt5),
                "Close>5%": len(cr_gt5),
                "MaxDD%": max_dd_pct,
                "Peak->Trough (Close)": dd_desc,
            }
        )

    print("\n================ ETF DATA HYGIENE & DRAWDOWN FORENSICS ================")
    print(
        f"Full-History (>25% Warmup+Eval Gaps): {len(full_split_flags)} "
        f"{'(' + ', '.join(full_split_flags[:6]) + ')' if full_split_flags else '(None)'}"
    )
    print(pd.DataFrame(per_etf_rows).to_string(index=False))

    if open_anoms:
        oa_df = pd.DataFrame(open_anoms)
        oa_df["_abs"] = oa_df["OpenGap%"].abs()
        top_oa = oa_df.sort_values("_abs", ascending=False).drop(columns=["_abs"]).head(8)
        print(f"\n--- Top 8 Largest Open Dislocations (out of {len(open_anoms)} inside Eval Window) ---")
        print(top_oa.to_string(index=False))

    if close_anoms:
        ca_df = pd.DataFrame(close_anoms)
        ca_df["_abs"] = ca_df["CloseRet%"].abs()
        top_ca = ca_df.sort_values("_abs", ascending=False).drop(columns=["_abs"]).head(8)
        print(f"\n--- Top 8 Largest Close-to-Close Moves (out of {len(close_anoms)} inside Eval Window) ---")
        print(top_ca.to_string(index=False))


def compute_rebalance_signal_dates(eval_dates: List[str], freq: str) -> set[str]:
    sig_dates = set()
    for i in range(len(eval_dates) - 1):
        d_cur = datetime.strptime(eval_dates[i], "%Y-%m-%d").date()
        d_nxt = datetime.strptime(eval_dates[i + 1], "%Y-%m-%d").date()
        if freq == "W":
            if d_cur.isocalendar()[:2] != d_nxt.isocalendar()[:2]:
                sig_dates.add(eval_dates[i])
        elif freq == "M":
            if (d_cur.year, d_cur.month) != (d_nxt.year, d_nxt.month):
                sig_dates.add(eval_dates[i])
        elif freq == "Y":
            if d_cur.year != d_nxt.year:
                sig_dates.add(eval_dates[i])
    return sig_dates


# =============================================================================
# 5. TACTICAL ROTATION SIGNAL GENERATOR (WITH RANK-BUFFER HYSTERESIS)
# =============================================================================

def compute_target_weights(
    dt: str,
    ind_frames: Dict[str, pd.DataFrame],
    cfg: RotationConfig,
    currently_held_risk: set[str],
) -> Dict[str, float]:
    if cfg.mode == "STATIC":
        return {sym: w for sym, w in cfg.static_weights if w > 0}

    cash_ret126 = float(ind_frames[DEFENSIVE_ETF].loc[dt, "ret126"])
    if pd.isna(cash_ret126):
        cash_ret126 = 0.025

    scored: List[Tuple[str, float]] = []
    for sym in RISK_ETFS:
        row = ind_frames[sym].loc[dt]
        c, s200, r126 = row["close"], row["sma200"], row["ret126"]
        if pd.isna(c) or pd.isna(s200) or pd.isna(r126):
            continue
        if cfg.require_above_200dma and float(c) <= float(s200):
            continue
        if cfg.require_beat_cash and float(r126) <= cash_ret126:
            continue

        metric = row["risk_adj_score"] if cfg.mode == "RISK_ADJ_MOM" else row["mom_score"]
        if pd.notna(metric):
            scored.append((sym, float(metric)))

    scored.sort(key=lambda x: x[1], reverse=True)
    ranked_syms = [sym for sym, _ in scored]

    keep_cutoff = cfg.top_n + cfg.rank_buffer
    chosen: List[str] = []
    for sym in ranked_syms[:keep_cutoff]:
        if sym in currently_held_risk and len(chosen) < cfg.top_n:
            chosen.append(sym)
    for sym in ranked_syms:
        if len(chosen) >= cfg.top_n:
            break
        if sym not in chosen:
            chosen.append(sym)

    slot_w = 1.0 / max(cfg.top_n, 1)
    weights: Dict[str, float] = {}
    for sym in chosen:
        weights[sym] = weights.get(sym, 0.0) + slot_w

    rem = max(0.0, 1.0 - sum(weights.values()))
    if rem > 1e-6:
        weights[DEFENSIVE_ETF] = round(rem, 6)

    return weights


# =============================================================================
# 6. CAUSAL PORTFOLIO SIMULATOR (EXACT PRE-TAX SHADOW + STRICT T+1 SWEEP)
# =============================================================================

def simulate_etf_rotation(
    exec_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ind_frames: Dict[str, pd.DataFrame],
    eval_dates: List[str],
    cfg: RotationConfig,
    fill_mode: str = "OPEN",
    pay_taxes: bool = True,
) -> Tuple[List[EtfTradeLog], pd.Series, pd.Series, Dict[str, object]]:
    cash = float(cfg.starting_capital)
    unsettled_cash = 0.0
    min_cash_seen = cash
    lots: Dict[str, List[TaxLot]] = {s: [] for s in ALL_ETFS}
    tax_ledger = AnnualTaxLedger(slab_tax_rate=cfg.slab_tax_rate)
    trade_logs: List[EtfTradeLog] = []

    sig_dates = compute_rebalance_signal_dates(eval_dates, cfg.rebalance_freq)
    pending_weights: Optional[Dict[str, float]] = None
    prev_target_weights: Dict[str, float] = {}
    sweep_weights: Optional[Dict[str, float]] = None
    first_day_initialized = False
    prev_fy = fiscal_year_key(eval_dates[0])

    nav_eq: List[Tuple[str, float]] = []
    post_tax_eq: List[Tuple[str, float]] = []
    risk_exposures: List[float] = []
    alloc_weight_sums: Dict[str, float] = {s: 0.0 for s in ALL_ETFS}

    def held_qty(sym: str) -> int:
        return sum(l.qty for l in lots[sym])

    def execute_sell(sym: str, dt: str, raw_px: float, sell_qty: int, reason: str) -> None:
        nonlocal cash, unsettled_cash
        if sell_qty <= 0 or pd.isna(raw_px):
            return
        fill_px = raw_px * (1.0 - cfg.slippage_pct_per_side)
        sell_val = fill_px * sell_qty

        rem_check = sell_qty
        is_overnight = True
        for lot in lots[sym]:
            if rem_check <= 0:
                break
            if lot.buy_date >= dt:
                is_overnight = False
                break
            rem_check -= lot.qty

        sell_chg = calc_etf_sell_charges(sym, sell_val, is_overnight=is_overnight)

        rem = sell_qty
        cost_basis = 0.0
        weighted_days = 0
        d_now = datetime.strptime(dt, "%Y-%m-%d").date()

        while rem > 0 and lots[sym]:
            lot = lots[sym][0]
            take = min(rem, lot.qty)
            proceeds_share = (sell_val - sell_chg) * (take / sell_qty)
            basis_share = lot.unit_cost * take
            gain = proceeds_share - basis_share
            h_days = (d_now - datetime.strptime(lot.buy_date, "%Y-%m-%d").date()).days
            tax_ledger.record_realized(sym, gain, h_days)
            cost_basis += basis_share
            weighted_days += h_days * take
            lot.qty -= take
            rem -= take
            if lot.qty == 0:
                lots[sym].pop(0)

        net_proceeds = sell_val - sell_chg
        if is_overnight:
            hold_20 = round(0.20 * sell_val, 2)
            cash += (net_proceeds - hold_20)
            unsettled_cash += hold_20
        else:
            cash += net_proceeds

        realized_pnl = net_proceeds - cost_basis
        trade_logs.append(
            EtfTradeLog(
                strategy=cfg.name,
                fill_mode=fill_mode,
                symbol=sym,
                side="SELL",
                trade_date=dt,
                qty=sell_qty,
                price=round(fill_px, 2),
                gross_value=round(sell_val, 2),
                charges_inr=sell_chg,
                realized_pnl=round(realized_pnl, 2),
                hold_days=int(round(weighted_days / sell_qty)),
                reason=reason,
            )
        )

    def execute_buy(sym: str, dt: str, raw_px: float, target_budget: float, reason: str) -> None:
        nonlocal cash
        if target_budget <= 100.0 or cash <= 100.0 or pd.isna(raw_px) or raw_px <= 0:
            return
        spend_cap = min(target_budget, cash)
        fill_px = raw_px * (1.0 + cfg.slippage_pct_per_side)
        qty = int(spend_cap // fill_px)
        while qty > 0 and (fill_px * qty + calc_etf_buy_charges(sym, fill_px * qty)) > cash:
            qty -= 1
        if qty <= 0:
            return

        buy_val = fill_px * qty
        buy_chg = calc_etf_buy_charges(sym, buy_val)
        cash -= (buy_val + buy_chg)
        unit_cost = (buy_val + buy_chg) / qty
        lots[sym].append(TaxLot(symbol=sym, buy_date=dt, qty=qty, unit_cost=unit_cost))
        trade_logs.append(
            EtfTradeLog(
                strategy=cfg.name,
                fill_mode=fill_mode,
                symbol=sym,
                side="BUY",
                trade_date=dt,
                qty=qty,
                price=round(fill_px, 2),
                gross_value=round(buy_val, 2),
                charges_inr=buy_chg,
                realized_pnl=0.0,
                hold_days=0,
                reason=reason,
            )
        )

    def raise_cash_for_tax(dt: str, tax_due: float, exec_px_map: Dict[str, float]) -> bool:
        """Sells holdings (LIQUIDCASE first) using net-of-slippage 80% proceeds so cash >= tax_due."""
        nonlocal cash
        sold_any = False
        if cash >= tax_due:
            return False
        order_syms = [DEFENSIVE_ETF] + sorted(
            RISK_ETFS,
            key=lambda s: held_qty(s) * exec_px_map.get(s, 0.0),
            reverse=True,
        )
        for sym in order_syms:
            if cash >= tax_due:
                break
            px = exec_px_map.get(sym)
            if held_qty(sym) <= 0 or not px or px <= 0:
                continue
            net_unit_t0 = px * (1.0 - cfg.slippage_pct_per_side) * 0.795
            shortfall = tax_due - cash
            need_qty = min(held_qty(sym), int(math.ceil((shortfall + 35.0) / max(net_unit_t0, 0.01))))
            if need_qty > 0:
                execute_sell(sym, dt, px, need_qty, "TAX_RAISE_SELL")
                sold_any = True
        return sold_any

    for dt in eval_dates:
        released_t1 = 0.0
        if unsettled_cash > 0.0:
            released_t1 = unsettled_cash
            cash += unsettled_cash
            unsettled_cash = 0.0

        pending_tax_due = 0.0
        cur_fy = fiscal_year_key(dt)
        if cur_fy != prev_fy:
            if pay_taxes:
                pending_tax_due = tax_ledger.settle_fy(fy_label=prev_fy)
            prev_fy = cur_fy

        if not first_day_initialized:
            master_idx = exec_df.index.get_loc(dt)
            prior_dt = exec_df.index[max(0, master_idx - 1)]
            pending_weights = compute_target_weights(str(prior_dt), ind_frames, cfg, set())
            first_day_initialized = True

        exec_px_map = {s: float(exec_df.loc[dt, s]) for s in ALL_ETFS if pd.notna(exec_df.loc[dt, s])}

        if pending_weights is not None:
            tot_exec_eq = max(
                0.0,
                cash + unsettled_cash + sum(held_qty(s) * exec_px_map[s] for s in exec_px_map) - pending_tax_due,
            )

            sells_needed: List[Tuple[str, int]] = []
            buys_needed: List[Tuple[str, float]] = []
            had_sell = False

            for sym in ALL_ETFS:
                if sym not in exec_px_map:
                    continue
                cur_q = held_qty(sym)
                cur_val = cur_q * exec_px_map[sym]
                cur_w = cur_val / tot_exec_eq if tot_exec_eq > 0 else 0.0
                tgt_w = pending_weights.get(sym, 0.0)
                prev_w = prev_target_weights.get(sym, 0.0)

                if tgt_w == 0.0 and cur_q > 0:
                    sells_needed.append((sym, cur_q))
                elif tgt_w > 0.0:
                    diff_val = tgt_w * tot_exec_eq - cur_val
                    if cur_q == 0:
                        if diff_val > 200.0:
                            buys_needed.append((sym, diff_val))
                    elif cfg.rebalance_existing_drift:
                        if abs(cur_w - tgt_w) > cfg.drift_band_pct:
                            if diff_val < -500.0:
                                qty_sell = min(cur_q, int(abs(diff_val) // exec_px_map[sym]))
                                if qty_sell > 0:
                                    sells_needed.append((sym, qty_sell))
                            elif diff_val > 500.0:
                                buys_needed.append((sym, diff_val))
                    else:
                        # No-drift-trim mode: only trim if target allocation decreased; only add if target increased
                        if tgt_w < prev_w - 1e-6 and diff_val < -500.0:
                            qty_sell = min(cur_q, int(abs(diff_val) // exec_px_map[sym]))
                            if qty_sell > 0:
                                sells_needed.append((sym, qty_sell))
                        elif tgt_w > prev_w + 1e-6 and diff_val > 500.0:
                            buys_needed.append((sym, diff_val))

            for sym, q_sell in sells_needed:
                execute_sell(sym, dt, exec_px_map[sym], q_sell, "REBAL_SELL")
                had_sell = True

            if pending_tax_due > 0.0:
                if raise_cash_for_tax(dt, pending_tax_due, exec_px_map):
                    had_sell = True
                cash -= min(cash, pending_tax_due)
                pending_tax_due = 0.0

            if buys_needed and cash > 100.0:
                total_buy_req = sum(b for _, b in buys_needed)
                for sym, req_amt in buys_needed:
                    alloc = cash * (req_amt / total_buy_req) if total_buy_req > cash else req_amt
                    execute_buy(sym, dt, exec_px_map[sym], alloc, "REBAL_BUY")

            prev_target_weights = dict(pending_weights)
            sweep_weights = dict(pending_weights) if had_sell else None
            pending_weights = None

        else:
            # 1) Standalone April FY-end tax payment (independent of T+1 sweep)
            had_tax_sell = False
            if pending_tax_due > 0.0:
                had_tax_sell = raise_cash_for_tax(dt, pending_tax_due, exec_px_map)
                cash -= min(cash, pending_tax_due)
                pending_tax_due = 0.0

            # 2) Sweep prior-session 20% T+1 settled cash if still available after tax
            if sweep_weights is not None and released_t1 > 200.0:
                if cash > 200.0:
                    tot_exec_eq = cash + unsettled_cash + sum(held_qty(s) * exec_px_map[s] for s in exec_px_map)
                    deficits: List[Tuple[str, float]] = []
                    for sym, tgt_w in sweep_weights.items():
                        if tgt_w <= 0 or sym not in exec_px_map:
                            continue
                        cur_val = held_qty(sym) * exec_px_map[sym]
                        deficit = tgt_w * tot_exec_eq - cur_val
                        if deficit > 150.0:
                            deficits.append((sym, deficit))
                    if deficits:
                        tot_def = sum(d for _, d in deficits)
                        for sym, d_amt in deficits:
                            execute_buy(sym, dt, exec_px_map[sym], cash * (d_amt / tot_def), "T1_SWEEP_BUY")
                if not had_tax_sell:
                    sweep_weights = None

            # 3) If today had a standalone tax sell, sweep its 20% T+1 proceeds tomorrow
            if had_tax_sell and sweep_weights is None:
                sweep_weights = dict(prev_target_weights) if prev_target_weights else {DEFENSIVE_ETF: 1.0}

        min_cash_seen = min(min_cash_seen, cash)

        close_map = {s: float(close_df.loc[dt, s]) for s in ALL_ETFS if pd.notna(close_df.loc[dt, s])}
        mtm_total = 0.0
        mtm_risk = 0.0
        for sym in ALL_ETFS:
            q = held_qty(sym)
            if q > 0 and sym in close_map:
                val = q * close_map[sym]
                mtm_total += val
                if sym in RISK_ETFS:
                    mtm_risk += val

        tot_eq = cash + unsettled_cash + mtm_total
        if tot_eq > 0:
            for sym in ALL_ETFS:
                q = held_qty(sym)
                if q > 0 and sym in close_map:
                    alloc_weight_sums[sym] += (q * close_map[sym]) / tot_eq

        est_open_tax = (
            tax_ledger.estimate_unrealized_tax(lots, close_map, dt, cfg.slippage_pct_per_side)
            if pay_taxes
            else 0.0
        )
        nav_eq.append((dt, max(1.0, tot_eq)))
        post_tax_eq.append((dt, max(1.0, tot_eq - est_open_tax)))
        risk_exposures.append((mtm_risk / tot_eq * 100.0) if tot_eq > 0 else 0.0)

        if dt in sig_dates:
            held_risk = {s for s in RISK_ETFS if held_qty(s) > 0}
            pending_weights = compute_target_weights(dt, ind_frames, cfg, held_risk)

    n_days = max(len(eval_dates), 1)
    alloc_pct = {s: round((alloc_weight_sums[s] / n_days) * 100.0, 1) for s in ALL_ETFS}
    nav_s = pd.Series([v for _, v in nav_eq], index=[d for d, _ in nav_eq], dtype=float)
    post_s = pd.Series([v for _, v in post_tax_eq], index=[d for d, _ in post_tax_eq], dtype=float)

    final_close_map = {
        s: float(close_df.loc[eval_dates[-1], s])
        for s in ALL_ETFS
        if pd.notna(close_df.loc[eval_dates[-1], s])
    }
    open_tax = (
        tax_ledger.estimate_unrealized_tax(lots, final_close_map, eval_dates[-1], cfg.slippage_pct_per_side)
        if pay_taxes
        else 0.0
    )

    stats: Dict[str, object] = {
        "risk_exp_pct": round(float(np.mean(risk_exposures)) if risk_exposures else 0.0, 1),
        "total_charges": round(sum(t.charges_inr for t in trade_logs), 1),
        "paid_tax": round(tax_ledger.total_tax_paid, 1),
        "open_tax": round(open_tax, 1),
        "total_tax": round(tax_ledger.total_tax_paid + open_tax, 1),
        "fy_tax_history": dict(tax_ledger.fy_tax_history),
        "min_cash": round(min_cash_seen, 2),
        "alloc_pct": alloc_pct,
    }
    return trade_logs, nav_s, post_s, stats


# =============================================================================
# 7. METRICS, BENCHMARKS & OPEN vs CLOSE COMPARISON REPORT
# =============================================================================

def calc_cagr(eq: pd.Series) -> float:
    if eq.empty or len(eq) < 2:
        return 0.0
    v0, v1 = float(eq.iloc[0]), float(eq.iloc[-1])
    if v0 <= 0 or v1 <= 0:
        return -100.0
    d0 = datetime.strptime(str(eq.index[0]), "%Y-%m-%d").date()
    d1 = datetime.strptime(str(eq.index[-1]), "%Y-%m-%d").date()
    yrs = max((d1 - d0).days / 365.25, 0.1)
    return round(((v1 / v0) ** (1.0 / yrs) - 1.0) * 100.0, 1)


def equity_metrics(eq: pd.Series) -> Dict[str, float]:
    cagr = calc_cagr(eq)
    dd = float((eq / eq.cummax() - 1.0).min() * 100.0) if len(eq) >= 2 else 0.0
    dret = eq.pct_change().dropna()
    sharpe = (
        float((dret.mean() / dret.std()) * math.sqrt(252.0))
        if len(dret) > 10 and dret.std() > 0
        else 0.0
    )
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return {"cagr": cagr, "max_dd": round(dd, 1), "sharpe": round(sharpe, 2), "calmar": round(calmar, 2)}


def build_single_etf_benchmark(
    symbol: str,
    exec_df: pd.DataFrame,
    close_df: pd.DataFrame,
    eval_dates: List[str],
    capital: float,
    slab_tax_rate: float,
    slip: float = 0.0015,
) -> Tuple[pd.Series, pd.Series, float]:
    valid_dates = [d for d in eval_dates if pd.notna(exec_df.loc[d, symbol]) and pd.notna(close_df.loc[d, symbol])]
    if len(valid_dates) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0

    d0 = valid_dates[0]
    buy_px = float(exec_df.loc[d0, symbol]) * (1.0 + slip)
    qty = int(capital // buy_px)
    while qty > 0 and (buy_px * qty + calc_etf_buy_charges(symbol, buy_px * qty)) > capital:
        qty -= 1
    buy_chg = calc_etf_buy_charges(symbol, buy_px * qty)
    rem_cash = capital - (buy_px * qty + buy_chg)
    unit_cost = (buy_px * qty + buy_chg) / max(qty, 1)

    pre_vals, post_vals = [], []
    d0_date = datetime.strptime(d0, "%Y-%m-%d").date()

    for dt in valid_dates:
        cl = float(close_df.loc[dt, symbol])
        eq = rem_cash + qty * cl
        gain = (cl * (1.0 - slip) - unit_cost) * qty
        h_days = (datetime.strptime(dt, "%Y-%m-%d").date() - d0_date).days
        ledger = AnnualTaxLedger(slab_tax_rate)
        ledger.record_realized(symbol, gain, h_days)
        tax = ledger.settle_fy()
        pre_vals.append(eq)
        post_vals.append(max(1.0, eq - tax))

    return (
        pd.Series(pre_vals, index=valid_dates, dtype=float),
        pd.Series(post_vals, index=valid_dates, dtype=float),
        buy_chg,
    )


def build_ew_4etf_benchmark(
    exec_df: pd.DataFrame,
    close_df: pd.DataFrame,
    eval_dates: List[str],
    capital: float,
    slab_tax_rate: float,
    slip: float = 0.0015,
    pay_taxes: bool = True,
) -> Tuple[pd.Series, pd.Series, Dict[str, object]]:
    """Causal Equal-Weight benchmark with identical SEBI 80/20 T+1 settlement & FY-end tax debit."""
    cash = float(capital)
    unsettled_cash = 0.0
    min_cash_seen = cash
    lots: Dict[str, List[TaxLot]] = {s: [] for s in RISK_ETFS}
    tax_ledger = AnnualTaxLedger(slab_tax_rate)
    total_chg = 0.0
    order_count = 0
    prev_fy = fiscal_year_key(eval_dates[0])
    sweep_avail: Optional[List[str]] = None
    nav_vals, post_vals = [], []

    def sell_slice(sym: str, dt: str, raw_px: float, sq: int) -> None:
        nonlocal cash, unsettled_cash, total_chg, order_count
        if sq <= 0:
            return
        px = raw_px * (1.0 - slip)
        sell_val = px * sq
        chg = calc_etf_sell_charges(sym, sell_val, True)
        total_chg += chg
        order_count += 1
        hold_20 = round(0.20 * sell_val, 2)
        cash += (sell_val - chg - hold_20)
        unsettled_cash += hold_20
        rem = sq
        d_now = datetime.strptime(dt, "%Y-%m-%d").date()
        while rem > 0 and lots[sym]:
            lot = lots[sym][0]
            tk = min(rem, lot.qty)
            hd = (d_now - datetime.strptime(lot.buy_date, "%Y-%m-%d").date()).days
            tax_ledger.record_realized(sym, (px - lot.unit_cost) * tk - chg * (tk / sq), hd)
            lot.qty -= tk
            rem -= tk
            if lot.qty == 0:
                lots[sym].pop(0)

    def buy_slice(sym: str, dt: str, raw_px: float, budget: float) -> None:
        nonlocal cash, total_chg, order_count
        if budget <= 150.0 or cash <= 150.0:
            return
        px = raw_px * (1.0 + slip)
        bq = int(min(budget, cash) // px)
        while bq > 0 and (px * bq + calc_etf_buy_charges(sym, px * bq)) > cash:
            bq -= 1
        if bq > 0:
            chg = calc_etf_buy_charges(sym, px * bq)
            total_chg += chg
            order_count += 1
            cash -= px * bq + chg
            lots[sym].append(TaxLot(sym, dt, bq, (px * bq + chg) / bq))

    for i, dt in enumerate(eval_dates):
        released_t1 = 0.0
        if unsettled_cash > 0.0:
            released_t1 = unsettled_cash
            cash += unsettled_cash
            unsettled_cash = 0.0

        cur_fy = fiscal_year_key(dt)
        avail = [s for s in RISK_ETFS if pd.notna(exec_df.loc[dt, s]) and pd.notna(close_df.loc[dt, s])]
        exec_map = {s: float(exec_df.loc[dt, s]) for s in avail}

        if i == 0 or (cur_fy != prev_fy):
            tax_due = 0.0
            if cur_fy != prev_fy:
                if pay_taxes:
                    tax_due = tax_ledger.settle_fy(fy_label=prev_fy)
                prev_fy = cur_fy

            tot_eq = max(0.0, cash + unsettled_cash + sum(sum(l.qty for l in lots[s]) * exec_map[s] for s in avail) - tax_due)
            tgt = tot_eq / max(len(avail), 1)
            had_sell = False

            for s in avail:
                cur_q = sum(l.qty for l in lots[s])
                cur_v = cur_q * exec_map[s]
                if cur_v > tgt * 1.05:
                    sq = min(cur_q, int((cur_v - tgt) // exec_map[s]))
                    if sq > 0:
                        sell_slice(s, dt, exec_map[s], sq)
                        had_sell = True

            if tax_due > 0.0:
                if cash < tax_due:
                    for s in sorted(avail, key=lambda x: sum(l.qty for l in lots[x]) * exec_map[x], reverse=True):
                        if cash >= tax_due:
                            break
                        cur_q = sum(l.qty for l in lots[s])
                        if cur_q <= 0 or exec_map[s] <= 0:
                            continue
                        net_unit_t0 = exec_map[s] * (1.0 - slip) * 0.795
                        sq = min(cur_q, int(math.ceil(((tax_due - cash) + 35.0) / max(net_unit_t0, 0.01))))
                        if sq > 0:
                            sell_slice(s, dt, exec_map[s], sq)
                            had_sell = True
                cash -= min(cash, tax_due)

            # Deploy cash proportionally across underweight ETFs
            deficits = []
            for s in avail:
                cur_v = sum(l.qty for l in lots[s]) * exec_map[s]
                if cur_v < tgt * 0.95:
                    deficits.append((s, tgt - cur_v))
            if deficits and cash > 200.0:
                tot_def = sum(d for _, d in deficits)
                for s, d_amt in deficits:
                    alloc = cash * (d_amt / tot_def) if tot_def > cash else d_amt
                    buy_slice(s, dt, exec_map[s], alloc)

            sweep_avail = list(avail) if had_sell else None

        elif sweep_avail is not None and released_t1 > 200.0 and cash > 200.0:
            tot_eq = cash + sum(sum(l.qty for l in lots[s]) * exec_map[s] for s in sweep_avail if s in exec_map)
            tgt = tot_eq / max(len(sweep_avail), 1)
            deficits = []
            for s in sweep_avail:
                if s not in exec_map:
                    continue
                cur_v = sum(l.qty for l in lots[s]) * exec_map[s]
                if tgt - cur_v > 150.0:
                    deficits.append((s, tgt - cur_v))
            if deficits:
                tot_def = sum(d for _, d in deficits)
                for s, d_amt in deficits:
                    buy_slice(s, dt, exec_map[s], cash * (d_amt / tot_def))
            sweep_avail = None

        min_cash_seen = min(min_cash_seen, cash)
        close_map = {s: float(close_df.loc[dt, s]) for s in avail}
        mtm = sum(sum(l.qty for l in lots[s]) * close_map[s] for s in avail)
        tot = cash + unsettled_cash + mtm
        open_tax = tax_ledger.estimate_unrealized_tax(lots, close_map, dt, slip) if pay_taxes else 0.0
        nav_vals.append(max(1.0, tot))
        post_vals.append(max(1.0, tot - open_tax))

    final_close_map = {s: float(close_df.loc[eval_dates[-1], s]) for s in RISK_ETFS if pd.notna(close_df.loc[eval_dates[-1], s])}
    open_tax_end = tax_ledger.estimate_unrealized_tax(lots, final_close_map, eval_dates[-1], slip) if pay_taxes else 0.0
    stats: Dict[str, object] = {
        "total_charges": round(total_chg, 1),
        "orders": order_count,
        "paid_tax": round(tax_ledger.total_tax_paid, 1),
        "open_tax": round(open_tax_end, 1),
        "min_cash": round(min_cash_seen, 2),
    }
    return (
        pd.Series(nav_vals, index=eval_dates, dtype=float),
        pd.Series(post_vals, index=eval_dates, dtype=float),
        stats,
    )


def run_suite_for_fill_mode(
    fill_mode: str,
    exec_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ind_frames: Dict[str, pd.DataFrame],
    eval_dates: List[str],
    h1_dates: List[str],
    h2_dates: List[str],
    configs: List[RotationConfig],
    capital: float,
    slab_tax_rate: float,
    out_dir: Path,
    save_trade_logs: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    summary_rows: List[dict] = []
    alloc_rows: List[dict] = []
    fy_tax_rows: List[dict] = []
    global_min_cash = capital

    for cfg in configs:
        # Exact zero-tax compounding shadow pass for true PreCAGR%
        _, pre_nav_s, _, _ = simulate_etf_rotation(
            exec_df, close_df, ind_frames, eval_dates, cfg, fill_mode=fill_mode, pay_taxes=False
        )
        # Real post-tax pass with April cash tax debits
        logs, nav_s, post_s, stats = simulate_etf_rotation(
            exec_df, close_df, ind_frames, eval_dates, cfg, fill_mode=fill_mode, pay_taxes=True
        )
        global_min_cash = min(global_min_cash, float(stats["min_cash"]))

        if save_trade_logs and logs:
            pd.DataFrame([asdict(x) for x in logs]).to_csv(
                out_dir / f"etf_trades_{fill_mode.lower()}_{cfg.name.lower()}.csv", index=False
            )
        m_nav = equity_metrics(nav_s)
        sells = [x for x in logs if x.side == "SELL"]
        avg_hold = round(float(np.mean([x.hold_days for x in sells])), 0) if sells else 0

        summary_rows.append(
            {
                "Strategy": cfg.name,
                "Ord": len(logs),
                "HoldD": int(avg_hold),
                "Pre%": calc_cagr(pre_nav_s),
                "Post%": calc_cagr(post_s),
                "MaxDD%": m_nav["max_dd"],
                "Shp": m_nav["sharpe"],
                "H1_NAV%": calc_cagr(nav_s.loc[h1_dates]),
                "H2_NAV%": calc_cagr(nav_s.loc[h2_dates]),
                "Chg": int(round(float(stats["total_charges"]))),
                "PaidTax": int(round(float(stats["paid_tax"]))),
                "OpenTax": int(round(float(stats["open_tax"]))),
            }
        )
        alloc_row = {"Strategy": cfg.name}
        alloc_row.update(stats["alloc_pct"])  # type: ignore[arg-type]
        alloc_rows.append(alloc_row)

        fy_row: Dict[str, object] = {"Strategy": cfg.name}
        fy_hist = stats["fy_tax_history"]  # type: ignore[assignment]
        for k, v in fy_hist.items():  # type: ignore[union-attr]
            fy_row[k] = int(round(float(v)))
        fy_row["Open"] = int(round(float(stats["open_tax"])))
        fy_tax_rows.append(fy_row)

    for b_sym in ("NIFTYBEES", "JUNIORBEES", "MID150BEES", "GOLDBEES", "LIQUIDCASE"):
        b_pre, b_post, b_chg = build_single_etf_benchmark(
            b_sym, exec_df, close_df, eval_dates, capital, slab_tax_rate
        )
        if b_pre.empty:
            continue
        m_pre = equity_metrics(b_pre)
        h1_sub = b_pre.reindex(h1_dates).dropna()
        h2_sub = b_pre.reindex(h2_dates).dropna()
        summary_rows.append(
            {
                "Strategy": f"BENCH_{b_sym}",
                "Ord": 1,
                "HoldD": len(b_pre),
                "Pre%": m_pre["cagr"],
                "Post%": calc_cagr(b_post),
                "MaxDD%": m_pre["max_dd"],
                "Shp": m_pre["sharpe"],
                "H1_NAV%": calc_cagr(h1_sub) if len(h1_sub) >= 20 else 0.0,
                "H2_NAV%": calc_cagr(h2_sub) if len(h2_sub) >= 20 else 0.0,
                "Chg": int(round(b_chg)),
                "PaidTax": 0,
                "OpenTax": int(round(float(b_pre.iloc[-1] - b_post.iloc[-1]))),
            }
        )

    ew_pre_nav, _, _ = build_ew_4etf_benchmark(
        exec_df, close_df, eval_dates, capital, slab_tax_rate, pay_taxes=False
    )
    ew_nav, ew_post, ew_stats = build_ew_4etf_benchmark(
        exec_df, close_df, eval_dates, capital, slab_tax_rate, pay_taxes=True
    )
    global_min_cash = min(global_min_cash, float(ew_stats["min_cash"]))
    m_ew_nav = equity_metrics(ew_nav)
    summary_rows.append(
        {
            "Strategy": "BENCH_EW_4ETF",
            "Ord": int(ew_stats["orders"]),  # type: ignore[arg-type]
            "HoldD": len(eval_dates),
            "Pre%": calc_cagr(ew_pre_nav),
            "Post%": calc_cagr(ew_post),
            "MaxDD%": m_ew_nav["max_dd"],
            "Shp": m_ew_nav["sharpe"],
            "H1_NAV%": calc_cagr(ew_nav.loc[h1_dates]),
            "H2_NAV%": calc_cagr(ew_nav.loc[h2_dates]),
            "Chg": int(round(float(ew_stats["total_charges"]))),
            "PaidTax": int(round(float(ew_stats["paid_tax"]))),
            "OpenTax": int(round(float(ew_stats["open_tax"]))),
        }
    )

    fy_df = pd.DataFrame(fy_tax_rows).fillna(0)
    for col in fy_df.columns:
        if col != "Strategy":
            fy_df[col] = fy_df[col].astype(int)

    return pd.DataFrame(summary_rows), pd.DataFrame(alloc_rows), fy_df, round(global_min_cash, 2)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Causal Multi-Year Tactical ETF Core-Rotation Validator")
    parser.add_argument("--eval-years", type=int, default=6, help="Total horizon in years (split 50/50 H1 Train vs H2 OOS)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Starting CNC cash capital in INR")
    parser.add_argument("--slab-tax-rate", type=float, default=0.20, help="Income slab tax rate for Gold STCG & LIQUIDCASE")
    parser.add_argument("--baseline-csv", type=str, default="data/nifty200_baseline.csv")
    parser.add_argument("--cache-dir", type=str, default="data_cache/etf_1d")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--offline-cache", action="store_true", help="Skip SmartAPI calls and use cached CSVs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_or_fetch_etf_universe(
        symbols=ALL_ETFS,
        cache_dir=Path(args.cache_dir),
        baseline_csv=Path(args.baseline_csv),
        eval_years=args.eval_years,
        offline_cache=args.offline_cache,
    )

    open_df, close_df, ind_frames, eval_dates, native_masks = prepare_etf_panels(
        raw_data, eval_years=args.eval_years
    )
    mid = len(eval_dates) // 2
    h1_dates = eval_dates[:mid]
    h2_dates = eval_dates[mid:]

    print(
        f"\nEvaluation Window : {eval_dates[0]} -> {eval_dates[-1]} ({len(eval_dates)} trading days)\n"
        f"  H1 (Train)      : {h1_dates[0]} -> {h1_dates[-1]} ({len(h1_dates)} days)\n"
        f"  H2 (Out-Sample) : {h2_dates[0]} -> {h2_dates[-1]} ({len(h2_dates)} days)"
    )

    # 1. Full-history warmup + eval Data Hygiene & Drawdown Forensics
    print_data_hygiene_forensics(open_df, close_df, eval_dates, native_masks)

    base = RotationConfig(starting_capital=args.capital, slab_tax_rate=args.slab_tax_rate)
    configs: List[RotationConfig] = [
        replace(base, name="01_TOP2_M_BUF0", mode="DUAL_MOM", rebalance_freq="M", top_n=2, rank_buffer=0),
        replace(base, name="01B_TOP2_M_BUF1", mode="DUAL_MOM", rebalance_freq="M", top_n=2, rank_buffer=1),
        replace(base, name="02_TOP2_W_BUF1", mode="DUAL_MOM", rebalance_freq="W", top_n=2, rank_buffer=1),
        replace(
            base,
            name="02B_TOP2_W_NODRIFT",
            mode="DUAL_MOM",
            rebalance_freq="W",
            top_n=2,
            rank_buffer=1,
            rebalance_existing_drift=False,
        ),
        replace(base, name="03_RISKADJ_W_BUF1", mode="RISK_ADJ_MOM", rebalance_freq="W", top_n=2, rank_buffer=1),
        replace(base, name="04_TOP1_W_BUF1", mode="DUAL_MOM", rebalance_freq="W", top_n=1, rank_buffer=1),
        replace(
            base,
            name="05_STATIC_60_20_20",
            mode="STATIC",
            rebalance_freq="Y",
            drift_band_pct=0.03,
            static_weights=(("NIFTYBEES", 0.60), ("GOLDBEES", 0.20), ("LIQUIDCASE", 0.20)),
        ),
    ]

    # 2. Run both Day T+1 OPEN and Day T+1 CLOSE execution suites
    open_df_sum, _, _, open_min_cash = run_suite_for_fill_mode(
        "OPEN", open_df, close_df, ind_frames, eval_dates, h1_dates, h2_dates,
        configs, args.capital, args.slab_tax_rate, out_dir, save_trade_logs=False
    )
    close_df_sum, close_alloc_df, close_fy_df, close_min_cash = run_suite_for_fill_mode(
        "CLOSE", close_df, close_df, ind_frames, eval_dates, h1_dates, h2_dates,
        configs, args.capital, args.slab_tax_rate, out_dir, save_trade_logs=True
    )

    close_csv = out_dir / "etf_rotation_summary_close.csv"
    close_df_sum.to_csv(close_csv, index=False)

    # 3. Compact Open vs Close Delta table
    comp_rows: List[dict] = []
    open_idx = open_df_sum.set_index("Strategy")
    close_idx = close_df_sum.set_index("Strategy")
    for strat in list(open_idx.index):
        if strat.startswith("BENCH_") and strat != "BENCH_EW_4ETF":
            continue
        o_r = open_idx.loc[strat]
        c_r = close_idx.loc[strat]
        comp_rows.append(
            {
                "Strategy": strat,
                "OpenPost%": o_r["Post%"],
                "ClosePost%": c_r["Post%"],
                "Delta%": round(float(c_r["Post%"]) - float(o_r["Post%"]), 1),
                "OpenDD%": o_r["MaxDD%"],
                "CloseDD%": c_r["MaxDD%"],
                "CloseShp": c_r["Shp"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "etf_rotation_open_vs_close.csv", index=False)

    print("\n================ DAY T+1 CLOSE FILL SUMMARY (IMMUNE TO 9:15 AM FREAK OPENS) ================")
    print(
        f"Cash Audit   : MinCash(OPEN)=Rs {open_min_cash:.2f} | MinCash(CLOSE)=Rs {close_min_cash:.2f} "
        f"(>=0 confirms zero hidden margin)"
    )
    print("NOTE: Pre% = exact zero-tax compounding shadow; H1/H2_NAV% = realized-cashflow NAV; 0.15% slip.")
    print(close_df_sum.to_string(index=False))

    print("\n================ OPEN vs CLOSE FILL SANITY CHECK (PHANTOM-OPEN TEST) ================")
    print(comp_df.to_string(index=False))

    print("\n--- FY-by-FY Realized Tax Paid & Terminal Open Tax (INR, T+1 Close Fills) ---")
    print(close_fy_df.to_string(index=False))

    print("\n--- Average Portfolio Allocation (% Time Weight, T+1 Close Fills) ---")
    print(close_alloc_df.to_string(index=False))
    print(f"\nSaved Close summary: {close_csv}")
    print("===========================================================================================\n")


if __name__ == "__main__":
    main()
