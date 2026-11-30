import argparse
import json
import os
import time
import urllib.request
import warnings
from collections import Counter, deque
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyotp
from SmartApi import SmartConnect

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. EXACT ALGO-PAPER-TRADER CONFIGURATION (1-TO-1 PARITY WITH orvwb_bot.py + orvwb_screener.py)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
EPOCH_DATE = date(2020, 1, 1)
BUCKET_DAYS_5M = 90             # Under SmartAPI's 100-day FIVE_MINUTE cap; prevents Swiss-cheese cache holes

LOOKBACK_DAYS = 99
STAGE1_LOOKBACK_DAYS = 45
STAGE1_TOP_N = 35
MIN_TRADES_99D = 8
MIN_SHARE_PRICE = 100.0
MAX_SHARE_PRICE = 15000.0
MAX_SPLIT_GAP = 0.25

CAPITAL_PER_TRADE = 100000.0
LIVE_START_CAPITAL_1X = 50000.0
MAX_DAILY_TRADES_CAP = 1
MAX_WATCHLIST_STOCKS = 10
SLIPPAGE_PER_SIDE = 0.0005      # 0.05% per side = 0.10% round-trip slippage
ENTRY_END_BAR_HHMM = "10:15"    # Tightened 09:30-10:20 IST entry window (last 5m bar 10:15)
EOD_EXIT_BAR_HHMM = "14:55"     # 14:55 5m bar closes at 15:00 IST (2026 CAS-safe cutoff)

CACHE_DIR = "orvwb_paper_parity_cache"

# Exact 10-stock fallback/static baseline from orvwb_bot.py
DEFAULT_WATCHLIST = [
    "POLICYBZR", "MCX", "JINDALSTEL", "VEDL", "LAURUSLABS",
    "SHRIRAMFIN", "HDFCAMC", "BHARTIARTL", "CDSL", "TRENT",
]

PSU_GRINDERS = ["SBIN", "BANKBARODA", "PNB", "CANBK", "NTPC", "POWERGRID", "COALINDIA"]

CONVICTION_CAP_MAP = {0: 70000.0, 1: 85000.0, 2: 115000.0, 3: 135000.0}
CONVICTION_LABEL_MAP = {
    0: "Tier C (0.70x)",
    1: "Tier B (0.85x)",
    2: "Tier A (1.15x)",
    3: "Tier A+ (1.35x)",
}
TIER_PRIORITY_MAP = {
    "Tier A+ (1.35x)": 1,
    "Tier A (1.15x)": 2,
    "Tier B (0.85x)": 3,
    "Tier C (0.70x)": 4,
}

# Exact 182-stock NSE Institutional Universe from orvwb_screener.py
INSTITUTIONAL_UNIVERSE = list(dict.fromkeys([
    # Commodities, Exchanges & Capital Markets
    "MCX", "CDSL", "BSE", "ANGELONE", "CAMS", "KFINTECH", "IEX", "MANAPPURAM", "MUTHOOTFIN",
    # Metals & Mining
    "VEDL", "JINDALSTEL", "TATASTEEL", "HINDALCO", "JSWSTEEL", "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO",
    # Banking & PSU Grinders
    "SBIN", "ICICIBANK", "HDFCBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB",
    "CANBK", "UNIONBANK", "IDFCFIRSTB", "FEDERALBNK", "AUBANK", "BANDHANBNK", "RBLBANK", "KARURVYSYA",
    # NBFCs, Insurance & Asset Management
    "BAJAJFINSV", "BAJFINANCE", "CHOLAFIN", "HDFCAMC", "SHRIRAMFIN", "PFC", "RECLTD",
    "IRFC", "HUDCO", "LICHSGFIN", "LTF", "M&MFIN", "POONAWALLA", "SBICARD", "SBILIFE", "HDFCLIFE", "ICICIPRULI",
    # Defense, Aerospace & Heavy Engineering
    "HAL", "BEL", "BHEL", "MAZDOCK", "COCHINSHIP", "BDL", "PARAS", "DATAPATTNS", "BEML",
    # Energy, Power & Oil/Gas
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "COALINDIA", "TATAPOWER", "ADANIPOWER", "ADANIGREEN",
    "ADANIENSOL", "JSWENERGY", "NHPC", "SJVN", "TORNTPOWER", "CESC", "BPCL", "HINDPETRO", "IOC", "GAIL", "PETRONET", "IGL",
    # Retail, Consumer & New-Age Tech
    "TRENT", "ETERNAL", "NYKAA", "PAYTM", "POLICYBZR", "DELHIVERY", "TITAN", "DMART", "INDHOTEL",
    "JUBLFOOD", "DEVYANI", "VBL", "GODREJCP", "DABUR", "MARICO", "COLPAL", "ITC", "HINDUNILVR", "NESTLEIND", "TATACONSUM",
    # EMS, Cables & Industrials
    "DIXON", "KAYNES", "AMBER", "SYRMA", "POLYCAB", "KEI", "HAVELLS", "VOLTAS", "BLUESTARCO",
    "CUMMINSIND", "SIEMENS", "ABB", "CGPOWER", "THERMAX", "ASTRAL", "SUPREMEIND", "PIIND",
    # Infrastructure, Ports & Real Estate
    "LT", "ADANIENT", "ADANIPORTS", "DLF", "GODREJPROP", "LODHA", "PRESTIGE", "OBEROIRLTY",
    "PHOENIXLTD", "NCC", "IRCON", "RVNL", "IRB", "GMRAIRPORT", "CONCOR", "ULTRACEMCO", "AMBUJACEM",
    # Automobiles & EV Supply Chain
    "TMPV", "M&M", "MARUTI", "BAJAJ-AUTO", "TVSMOTOR", "EICHERMOT", "HEROMOTOCO",
    "ASHOKLEY", "BHARATFORG", "SONACOMS", "MOTHERSON", "EXIDEIND", "ARE&M", "BALKRISIND", "APOLLOTYRE",
    # IT, Software & Telecom
    "BHARTIARTL", "INDUSTOWER", "TATACOMM", "PERSISTENT", "COFORGE", "TCS", "INFY",
    "HCLTECH", "WIPRO", "TECHM", "LTIM", "MPHASIS", "KPITTECH", "TATAELXSI", "OFSS", "CYIENT",
    # Pharma & Healthcare
    "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA", "BIOCON", "ZYDUSLIFE",
    "TORNTPHARM", "ALKEM", "LAURUSLABS", "GRANULES", "APOLLOHOSP", "MAXHEALTH", "FORTIS", "SYNGENE",
]))


# ==============================================================================
# 2. EXACT 2026 ANGEL ONE MIS CHARGES & P&L ENGINE (1-TO-1 WITH orvwb_bot.py)
# ==============================================================================
def calculate_angel_one_charges(
    entry_val: float, exit_val: float, side: str = "LONG", exchange: str = "NSE", orders: int = 2
) -> float:
    turnover = entry_val + exit_val
    if turnover <= 0:
        return 0.0

    b_entry = max(5.0, min(20.0, entry_val * 0.001))
    if orders == 3:
        b_ex1 = max(5.0, min(20.0, (exit_val * 0.35) * 0.001))
        b_ex2 = max(5.0, min(20.0, (exit_val * 0.65) * 0.001))
        brokerage = b_entry + b_ex1 + b_ex2
    else:
        b_exit = max(5.0, min(20.0, exit_val * 0.001))
        brokerage = b_entry + b_exit

    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    stt = float(round(sell_val * 0.00025))
    exch_rate = 0.0000307 if exchange == "NSE" else 0.0000375
    exch_txn = turnover * exch_rate
    sebi = turnover * 0.000001
    stamp = float(round(buy_val * 0.00003))
    gst = 0.18 * (brokerage + exch_txn + sebi)

    return float(brokerage + stt + exch_txn + sebi + stamp + gst)


def infer_order_count(engine: str, status: str) -> int:
    s = str(status)
    is_eng_a = "Engine A" in str(engine)
    if is_eng_a and ("TP1" in s or "Full TP2" in s):
        return 3
    return 2


def compute_real_trade_pnl_breakdown(
    entry_price: float,
    per_share_gross: float,
    side: str,
    exchange: str,
    status: str,
    capital: float,
    engine: str = "Engine A (35/65)",
    orders: int | None = None,
) -> tuple:
    qty = int(capital // entry_price)
    if qty < 1:
        return 0.0, 0.0, 0.0, 0.0

    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = max(0.0, (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl))

    n_orders = orders if orders is not None else infer_order_count(engine, status)
    charges = calculate_angel_one_charges(entry_val, exit_val, side=side, exchange=exchange, orders=n_orders)
    slippage = (entry_val + exit_val) * SLIPPAGE_PER_SIDE
    net_pnl = round(gross_pnl - charges - slippage, 2)
    return round(gross_pnl, 2), round(charges, 2), round(slippage, 2), net_pnl


def compute_real_trade_pnl(
    entry_price: float,
    per_share_gross: float,
    side: str,
    exchange: str,
    status: str,
    capital: float,
    engine: str = "Engine A (35/65)",
    orders: int | None = None,
) -> float:
    return compute_real_trade_pnl_breakdown(
        entry_price, per_share_gross, side, exchange, status, capital, engine=engine, orders=orders
    )[3]


# ==============================================================================
# 3. SMARTAPI CLIENT-SIDE RATE LIMITER + AUTO-RELOGIN + EPOCH-BUCKET CACHE
# ==============================================================================
class SmartAPIRateLimiter:
    """Enforces <= 36 req/min and >= 1.65s spacing to stay under SmartAPI's 2/sec & 40/min limits."""
    def __init__(self, max_per_min: int = 36, min_spacing: float = 1.65):
        self.max_per_min = max_per_min
        self.min_spacing = min_spacing
        self.calls = deque()
        self.last_ts = 0.0
        self.total_calls = 0

    def wait(self):
        now = time.monotonic()
        delta = now - self.last_ts
        if delta < self.min_spacing:
            time.sleep(self.min_spacing - delta)
            now = time.monotonic()
        while self.calls and (now - self.calls[0]) >= 60.5:
            self.calls.popleft()
        if len(self.calls) >= self.max_per_min:
            sleep_s = 60.5 - (now - self.calls[0])
            if sleep_s > 0:
                time.sleep(sleep_s)
            now = time.monotonic()
            while self.calls and (now - self.calls[0]) >= 60.5:
                self.calls.popleft()
        self.calls.append(now)
        self.last_ts = now
        self.total_calls += 1


def _extract_error_code(res: dict) -> str:
    if not isinstance(res, dict):
        return ""
    return str(res.get("errorcode") or res.get("errorCode") or "").upper()


def get_angel_session():
    api_key = os.environ.get("ANGEL_API_KEY", "").strip()
    client_code = (os.environ.get("ANGEL_CLIENT_CODE") or os.environ.get("ANGEL_CLIENT_ID") or "").strip()
    pin = (os.environ.get("ANGEL_PIN") or os.environ.get("ANGEL_PASSWORD") or "").strip()
    totp_secret = os.environ.get("ANGEL_TOTP_SECRET", "").strip().replace(" ", "")
    if not all([api_key, client_code, pin, totp_secret]):
        raise RuntimeError(
            "Missing Angel One secrets (ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET)."
        )

    for attempt in range(4):
        try:
            smart_api = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            data = smart_api.generateSession(client_code, pin, totp)
            if data and data.get("status"):
                return smart_api
            print(f"Login attempt {attempt + 1} failed: {data}. Retrying in 5s...")
        except Exception as e:
            print(f"Login exception on attempt {attempt + 1}: {e}")
        time.sleep(5)
    raise RuntimeError("Angel One Login Failed after 4 attempts.")


def load_nse_token_map(symbols: list) -> dict:
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                master = json.loads(resp.read().decode())
            wanted = {f"{s}-EQ": s for s in symbols}
            tokens = {}
            for row in master:
                if row.get("exch_seg") == "NSE":
                    tsym = row.get("symbol", "")
                    if tsym in wanted:
                        tokens[wanted[tsym]] = str(row["token"])
            return tokens
        except Exception as e:
            print(f"ScripMaster attempt {attempt + 1} failed: {e}")
            time.sleep(3)
    raise RuntimeError("Failed to download OpenAPIScripMaster.json")


def _clean_candle_df(raw_rows: list, intraday: bool) -> pd.DataFrame:
    if not raw_rows:
        return pd.DataFrame()
    df = pd.DataFrame(raw_rows, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(IST).dt.tz_localize(None)
    df.drop_duplicates(subset=["Timestamp"], keep="last", inplace=True)
    df.sort_values("Timestamp", inplace=True)
    df.set_index("Timestamp", inplace=True)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
    if intraday:
        df = df.between_time("09:15", "15:25")
    return df


def _smartapi_pull_chunk(session_box: list, limiter: SmartAPIRateLimiter, params: dict, label: str) -> tuple:
    """
    Returns (status_str, rows) where status_str in ('ok', 'error').
    Auto-refreshes SmartAPI JWT session on AB1010 / AG8001 / AG8002.
    """
    for attempt in range(5):
        limiter.wait()
        try:
            res = session_box[0].getCandleData(params)
            if res and res.get("status"):
                return "ok", (res.get("data") or [])
            err_code = _extract_error_code(res)
            if err_code in ("AB1010", "AG8001", "AG8002"):
                print(f"  [Session {err_code}] {label}: refreshing SmartAPI session...")
                try:
                    session_box[0] = get_angel_session()
                except Exception as re_err:
                    print(f"  [Re-login Err] {re_err}")
                time.sleep(3.0)
            elif err_code in ("AB1004", "AB1021", "AB2001"):
                backoff = min(60.0, 5.0 * (2 ** attempt))
                print(f"  [Throttle {err_code}] {label}: backing off {backoff:.0f}s...")
                time.sleep(backoff)
            else:
                time.sleep(2.5 * (attempt + 1))
        except Exception as e:
            backoff = min(60.0, 5.0 * (2 ** attempt))
            print(f"  [HTTP/SDK Err] {label} ({e}): backing off {backoff:.0f}s...")
            time.sleep(backoff)
    print(f"  [WARN] Failed chunk for {label} ({params['fromdate']}..{params['todate']})")
    return "error", []


def load_or_fetch_daily(
    session_box: list, limiter: SmartAPIRateLimiter, sym: str, token: str,
    start_dt: datetime, end_dt: datetime, cache_dir: str
) -> pd.DataFrame:
    """Caches 1D candles with (from, to) metadata so younger/demerged stocks like TMPV don't re-fetch endlessly."""
    d_dir = os.path.join(cache_dir, "1d")
    os.makedirs(d_dir, exist_ok=True)
    cpath = os.path.join(d_dir, f"{sym}.pkl")
    mpath = os.path.join(d_dir, f"{sym}.meta.json")
    req_start_s = start_dt.strftime("%Y-%m-%d")
    req_end_s = end_dt.strftime("%Y-%m-%d")

    cached = pd.read_pickle(cpath) if os.path.exists(cpath) else pd.DataFrame()
    if os.path.exists(mpath) and not cached.empty:
        try:
            with open(mpath, "r") as f:
                meta = json.load(f)
            if meta.get("from") <= req_start_s and meta.get("to") >= req_end_s:
                return cached
        except Exception:
            pass

    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": "ONE_DAY",
        "fromdate": f"{req_start_s} 09:15",
        "todate": f"{req_end_s} 15:30",
    }
    status, rows = _smartapi_pull_chunk(session_box, limiter, params, f"{sym}_1D")
    if status != "ok":
        return cached

    df_new = _clean_candle_df(rows, intraday=False)
    if not cached.empty and not df_new.empty:
        df = pd.concat([cached, df_new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = df_new if not df_new.empty else cached

    if not df.empty:
        df.to_pickle(cpath)
        with open(mpath, "w") as f:
            json.dump({"from": req_start_s, "to": req_end_s}, f)
    return df


def _iter_90d_buckets(start_d: date, end_d: date) -> list:
    """Epoch-anchored 90-day buckets so completed historical buckets are immutable and partial failures never create cache holes."""
    b0 = (start_d - EPOCH_DATE).days // BUCKET_DAYS_5M
    b1 = (end_d - EPOCH_DATE).days // BUCKET_DAYS_5M
    out = []
    for bid in range(b0, b1 + 1):
        bs = EPOCH_DATE + timedelta(days=bid * BUCKET_DAYS_5M)
        be = EPOCH_DATE + timedelta(days=(bid + 1) * BUCKET_DAYS_5M - 1)
        is_closed_bucket = be < end_d
        out.append((bid, bs, min(be, end_d), is_closed_bucket))
    return out


def load_or_fetch_5m(
    session_box: list, limiter: SmartAPIRateLimiter, sym: str, token: str,
    start_dt: datetime, end_dt: datetime, cache_dir: str
) -> pd.DataFrame:
    b_dir = os.path.join(cache_dir, "5m_buckets", sym)
    os.makedirs(b_dir, exist_ok=True)
    buckets = _iter_90d_buckets(start_dt.date(), end_dt.date())
    frames = []

    for bid, bs, be, is_closed in buckets:
        bpath = os.path.join(b_dir, f"b{bid}.pkl")
        mpath = os.path.join(b_dir, f"b{bid}.meta.json")
        be_str = be.strftime("%Y-%m-%d")

        use_cached = False
        if os.path.exists(bpath) and os.path.exists(mpath):
            try:
                with open(mpath, "r") as f:
                    meta = json.load(f)
                if meta.get("closed") is True or meta.get("to", "") >= be_str:
                    use_cached = True
            except Exception:
                use_cached = False

        if use_cached:
            bdf = pd.read_pickle(bpath)
            if not bdf.empty:
                frames.append(bdf)
            continue

        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": f"{bs.strftime('%Y-%m-%d')} 09:15",
            "todate": f"{be_str} 15:30",
        }
        status, rows = _smartapi_pull_chunk(session_box, limiter, params, f"{sym}_5M_b{bid}")
        if status == "ok":
            bdf = _clean_candle_df(rows, intraday=True)
            bdf.to_pickle(bpath)
            with open(mpath, "w") as f:
                json.dump({"from": bs.strftime("%Y-%m-%d"), "to": be_str, "closed": is_closed}, f)
            if not bdf.empty:
                frames.append(bdf)
        elif os.path.exists(bpath):
            bdf = pd.read_pickle(bpath)
            if not bdf.empty:
                frames.append(bdf)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    start_ts = pd.Timestamp(start_dt.strftime("%Y-%m-%d 09:15"))
    end_ts = pd.Timestamp(end_dt.strftime("%Y-%m-%d 15:30"))
    return df[(df.index >= start_ts) & (df.index <= end_ts)]


# ==============================================================================
# 4. EXACT ORVWB v6 5m SIMULATOR (BAR-CLOSE PARITY + NEXT-BAR OPEN CHECK)
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["AVG_VOL"] = df["Volume"].rolling(20).mean()

    df["Date"] = df.index.date
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def simulate_orvwb_v6(
    df: pd.DataFrame, symbol: str, exchange: str = "NSE", fill_mode: str = "bar_close"
) -> list:
    """
    fill_mode='bar_close': Exact 1-to-1 copy of orvwb_bot.py (09:30-10:20 entries, 15:00 CAS exit).
    fill_mode='next_open': Realism check filling confirmed signal at Next-Bar Open.
    """
    if df.empty:
        return []
    df = compute_indicators(df)
    use_eng_a = not any(psu in symbol.upper() for psu in PSU_GRINDERS)
    engine_name = "Engine A (35/65)" if use_eng_a else "Engine B (2.5R Run)"
    trades = []
    prev_day_close = None

    for trade_date, day_df in df.groupby("Date"):
        day_open = float(day_df["Open"].iloc[0])
        day_last = float(day_df["Close"].iloc[-1])

        if prev_day_close is not None and prev_day_close > 0:
            if abs(day_open / prev_day_close - 1.0) > MAX_SPLIT_GAP:
                prev_day_close = day_last
                continue
        prev_day_close = day_last

        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            continue

        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())
        or_mid = (or_high + or_low) * 0.5
        or_width = or_high - or_low

        entry_end = ENTRY_END_BAR_HHMM
        active_bars = day_df.between_time("09:30", EOD_EXIT_BAR_HHMM)
        if len(active_bars) < 1:
            continue

        pos = 0
        pending = None
        entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
        tp1_hit = False
        entry_time = None
        realized_r = 0.0
        rem_weight = 1.0
        exit_reason = ""
        exit_price = 0.0
        last_close = 0.0
        orders_used = 2

        for ts, row in active_bars.iterrows():
            t_str = ts.strftime("%H:%M")
            c, h, l, o, v = (
                float(row["Close"]), float(row["High"]), float(row["Low"]),
                float(row["Open"]), float(row["Volume"]),
            )
            atr, vwap, ema20, avg_vol = (
                float(row["ATR"]), float(row["VWAP"]), float(row["EMA20"]), float(row["AVG_VOL"]),
            )
            last_close = c

            if np.isnan(atr) or np.isnan(avg_vol) or atr <= 0:
                continue

            just_filled_at_open = False
            if pending is not None and pos == 0:
                p_side, p_sig_time, p_atr, p_sig_l, p_sig_h = pending
                pending = None
                if MIN_SHARE_PRICE <= o <= MAX_SHARE_PRICE:
                    pos = p_side
                    entry_time = p_sig_time
                    entry_price = o
                    if pos == 1:
                        raw_sl = min(or_mid - 0.75 * p_atr, p_sig_l - 0.30 * p_atr)
                        active_stop = min(raw_sl, entry_price - 0.75 * p_atr) if use_eng_a else (or_low - 1.0 * p_atr)
                        init_risk = max(entry_price - active_stop, 0.05)
                        tp1_price = entry_price + 1.0 * init_risk
                        tp2_price = entry_price + 2.5 * init_risk
                    else:
                        raw_sl = max(or_mid + 0.75 * p_atr, p_sig_h + 0.30 * p_atr)
                        active_stop = max(raw_sl, entry_price + 0.75 * p_atr) if use_eng_a else (or_high + 1.0 * p_atr)
                        init_risk = max(active_stop - entry_price, 0.05)
                        tp1_price = entry_price - 1.0 * init_risk
                        tp2_price = entry_price - 2.5 * init_risk
                    just_filled_at_open = True

            if pos != 0:
                if pos == 1:
                    if ((not just_filled_at_open) and o <= active_stop) or l <= active_stop:
                        fill_px = o if ((not just_filled_at_open) and o <= active_stop) else active_stop
                        realized_r += rem_weight * ((fill_px - entry_price) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and h >= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price + (0.15 * init_risk)
                        tp1_hit = True
                    if h >= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (+2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break
                elif pos == -1:
                    if ((not just_filled_at_open) and o >= active_stop) or h >= active_stop:
                        fill_px = o if ((not just_filled_at_open) and o >= active_stop) else active_stop
                        realized_r += rem_weight * ((entry_price - fill_px) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and l <= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price - (0.15 * init_risk)
                        tp1_hit = True
                    if l <= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (-2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break

                if t_str >= EOD_EXIT_BAR_HHMM:
                    move = (c - entry_price) if pos == 1 else (entry_price - c)
                    realized_r += rem_weight * (move / init_risk)
                    exit_price = c
                    exit_reason = "TP1 + 15:00 EOD" if tp1_hit else "15:00 EOD Square-Off"
                    orders_used = 3 if tp1_hit else 2
                    pos = 0
                    break

            if pos == 0 and pending is None and entry_time is None and t_str <= entry_end:
                if c < MIN_SHARE_PRICE or c > MAX_SHARE_PRICE:
                    continue

                bar_range = max(h - l, 0.05)
                body_pct = abs(c - o) / bar_range

                if use_eng_a:
                    or_valid = 0 < or_width <= (3.4 * atr)
                    has_vol = v >= (1.10 * avg_vol)
                    strong_body = body_pct >= 0.45
                    bull_top = ((h - c) / bar_range) <= 0.35
                    bear_bot = ((c - l) / bar_range) <= 0.35

                    long_sig = (
                        or_valid and has_vol and strong_body and bull_top
                        and (c > or_high) and (c > vwap) and (c > ema20)
                    )
                    short_sig = (
                        or_valid and has_vol and strong_body and bear_bot
                        and (c < or_low) and (c < vwap) and (c < ema20)
                    )
                else:
                    has_vol = v > (1.20 * avg_vol)
                    long_sig = has_vol and (c > or_high) and (c > vwap)
                    short_sig = has_vol and (c < or_low) and (c < vwap)

                if long_sig or short_sig:
                    sig_side = 1 if long_sig else -1
                    if fill_mode == "next_open":
                        pending = (sig_side, t_str, atr, l, h)
                    else:
                        pos = sig_side
                        entry_time = t_str
                        entry_price = c
                        if pos == 1:
                            raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                            active_stop = min(raw_sl, entry_price - 0.75 * atr) if use_eng_a else (or_low - 1.0 * atr)
                            init_risk = max(entry_price - active_stop, 0.05)
                            tp1_price = entry_price + 1.0 * init_risk
                            tp2_price = entry_price + 2.5 * init_risk
                        else:
                            raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                            active_stop = max(raw_sl, entry_price + 0.75 * atr) if use_eng_a else (or_high + 1.0 * atr)
                            init_risk = max(active_stop - entry_price, 0.05)
                            tp1_price = entry_price - 1.0 * init_risk
                            tp2_price = entry_price - 2.5 * init_risk

        if entry_time is not None and pos != 0 and exit_reason == "":
            move = (last_close - entry_price) if pos == 1 else (entry_price - last_close)
            realized_r += rem_weight * (move / init_risk)
            exit_price = last_close
            exit_reason = "TP1 + 15:00 EOD" if tp1_hit else "15:00 EOD Square-Off"
            orders_used = 3 if tp1_hit else 2

        if entry_time is not None and exit_reason != "":
            side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
            per_share_gross = realized_r * init_risk
            base_pnl = compute_real_trade_pnl(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                CAPITAL_PER_TRADE, engine=engine_name, orders=orders_used,
            )
            g50, f50, s50, pnl_50k = compute_real_trade_pnl_breakdown(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                LIVE_START_CAPITAL_1X, engine=engine_name, orders=orders_used,
            )
            trades.append({
                "Date": str(trade_date),
                "Ticker": f"{symbol}.{exchange}",
                "Symbol": symbol,
                "Engine": engine_name,
                "Side": side_str,
                "Entry_Time": entry_time,
                "Entry_Price": round(entry_price, 2),
                "Stop_Loss": round(active_stop, 2),
                "Target_2.5R": round(tp2_price, 2),
                "Exit_Price": round(exit_price, 2),
                "Result_R": round(realized_r, 4),
                "_Per_Share_Gross": per_share_gross,
                "Orders": orders_used,
                "Base_1L_PnL": base_pnl,
                "Gross_50k": g50,
                "Fees_50k": f50,
                "Slip_50k": s50,
                "Net_PnL_50k_1x": pnl_50k,
                "Status": exit_reason,
            })
    return trades


# ==============================================================================
# 5. ZERO-LOOKAHEAD SATURDAY WALK-FORWARD ENGINE (EXACT STAGE 1 + STAGE 2 + BOT)
# ==============================================================================
def iso_week_saturday(iso_year: int, iso_week: int) -> pd.Timestamp:
    """Exact preceding Saturday (matching Screener.yml cron '30 4 * * 6' even on Monday holidays)."""
    iso_monday = pd.Timestamp.fromisocalendar(iso_year, iso_week, 1)
    return iso_monday - pd.Timedelta(days=2)


def run_stage1_as_of(daily_map: dict, as_of_sat: pd.Timestamp) -> list:
    cutoff_45d = as_of_sat - pd.Timedelta(days=STAGE1_LOOKBACK_DAYS)
    rows = []
    for sym, df in daily_map.items():
        if df.empty:
            continue
        sub = df[(df.index >= cutoff_45d) & (df.index < as_of_sat)]
        if len(sub) < 12:
            continue
        c = sub["Close"].astype(float)
        h = sub["High"].astype(float)
        l = sub["Low"].astype(float)
        o = sub["Open"].astype(float)
        v = sub["Volume"].astype(float)

        last_px = float(c.iloc[-1])
        if last_px < MIN_SHARE_PRICE or last_px > MAX_SHARE_PRICE:
            continue

        turnover_cr = float((c * v).tail(20).mean() / 1e7)
        if turnover_cr < 25.0:
            continue

        range_pct = float(((h - l) / c.clip(lower=1.0) * 100.0).tail(20).mean())
        body_eff = float(((c - o).abs() / (h - l).clip(lower=0.05)).tail(20).mean())
        regime_score = round(range_pct * (0.5 + body_eff) * np.log1p(max(turnover_cr, 1.0)), 2)
        rows.append((sym, regime_score))

    rows.sort(key=lambda x: x[1], reverse=True)
    return [sym for sym, _ in rows[:STAGE1_TOP_N]]


def run_stage2_as_of(finalist_symbols: list, trades_by_sym: dict, as_of_sat: pd.Timestamp) -> list:
    as_of_str = as_of_sat.strftime("%Y-%m-%d")
    cutoff_99d = (as_of_sat - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    cutoff_45d = (as_of_sat - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    cutoff_30d = (as_of_sat - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    scored = []
    for sym in finalist_symbols:
        tdf = trades_by_sym.get(sym)
        if tdf is None or tdf.empty:
            continue
        sub = tdf[(tdf["Date"] >= cutoff_99d) & (tdf["Date"] < as_of_str)]
        if len(sub) < MIN_TRADES_99D:
            continue

        last_px = float(sub["Entry_Price"].iloc[-1])
        if last_px < MIN_SHARE_PRICE or last_px > MAX_SHARE_PRICE:
            continue

        pnl_s = sub["Net_PnL_50k_1x"].astype(float)
        wins = float(pnl_s[pnl_s > 0].sum())
        losses = float(abs(pnl_s[pnl_s <= 0].sum()))
        pf = round(min(wins / losses, 5.0), 2) if losses > 0 else 5.0
        wr = round((pnl_s > 0).mean() * 100.0, 1)
        net_pnl = round(float(pnl_s.sum()), 2)
        pnl_45d = round(float(sub[sub["Date"] >= cutoff_45d]["Net_PnL_50k_1x"].astype(float).sum()), 2)
        pnl_30d = round(float(sub[sub["Date"] >= cutoff_30d]["Net_PnL_50k_1x"].astype(float).sum()), 2)
        comp = round(0.50 * net_pnl + 0.30 * (pnl_45d * 1.6) + 0.20 * (pnl_30d * 2.2), 2)

        quality_pass = (
            (pf >= 1.50)
            and (wr >= 52.5)
            and (net_pnl > 1000.0)
            and (pnl_45d > 0.0)
            and (pnl_30d >= 0.0)
        )
        if quality_pass:
            scored.append((comp, pf, pnl_45d, sym))

    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return [sym for _, _, _, sym in scored[:MAX_WATCHLIST_STOCKS]]


def score_day_trades_causally(day_str: str, active_watchlist: list, trades_by_sym: dict) -> pd.DataFrame:
    if not active_watchlist:
        return pd.DataFrame()

    cutoff_99d = (pd.Timestamp(day_str) - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    rank_map = {f"{sym}.NSE": idx for idx, sym in enumerate(active_watchlist)}

    frames = []
    has_today = False
    for sym in active_watchlist:
        tdf = trades_by_sym.get(sym)
        if tdf is None or tdf.empty:
            continue
        sub = tdf[(tdf["Date"] >= cutoff_99d) & (tdf["Date"] <= day_str)]
        if not sub.empty:
            frames.append(sub)
            if (sub["Date"] == day_str).any():
                has_today = True

    if not has_today or not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(by=["Date", "Entry_Time", "Ticker"]).reset_index(drop=True)

    prior_3_sum = (
        df.groupby("Ticker")["Base_1L_PnL"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())
        .fillna(0.0)
    )
    expanding_mean_r = (
        df.groupby("Ticker")["Result_R"]
        .transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
        .fillna(0.35)
    )

    today_mask = df["Date"] == day_str
    t_df = df[today_mask].copy()
    t_prior3 = prior_3_sum[today_mask]
    t_exp_r = expanding_mean_r[today_mask]

    same_cnt, opp_cnt = [], []
    for idx, row in t_df.iterrows():
        sub = t_df[(t_df["Entry_Time"] <= row["Entry_Time"]) & (t_df.index != idx)]
        same_cnt.append(int((sub["Side"] == row["Side"]).sum()))
        opp_cnt.append(int((sub["Side"] != row["Side"]).sum()))

    same_s = pd.Series(same_cnt, index=t_df.index)
    opp_s = pd.Series(opp_cnt, index=t_df.index)
    breadth_adj = np.where((same_s >= 1) & (opp_s == 0), 1, np.where(opp_s >= 1, -1, 0))

    is_prime = (t_df["Entry_Time"] <= ENTRY_END_BAR_HHMM).astype(int)
    base_scores = is_prime + (t_exp_r >= 0.30).astype(int) + (t_prior3 <= 0.0).astype(int)
    scores = (base_scores + breadth_adj).clip(0, 3)

    t_df["Conviction"] = scores.map(CONVICTION_LABEL_MAP)
    trade_cap = scores.map(CONVICTION_CAP_MAP)

    g_ad, f_ad, s_ad, n_ad = [], [], [], []
    for idx, r in t_df.iterrows():
        ga, fa, sa, na = compute_real_trade_pnl_breakdown(
            float(r["Entry_Price"]), float(r["_Per_Share_Gross"]), str(r["Side"]),
            "NSE", str(r["Status"]), float(trade_cap.loc[idx]),
            engine=str(r["Engine"]), orders=int(r["Orders"]),
        )
        g_ad.append(ga); f_ad.append(fa); s_ad.append(sa); n_ad.append(na)

    t_df["Gross_Adap"] = g_ad
    t_df["Fees_Adap"] = f_ad
    t_df["Slip_Adap"] = s_ad
    t_df["Net_PnL_INR"] = n_ad

    t_df["_Tier_Priority"] = t_df["Conviction"].map(TIER_PRIORITY_MAP).fillna(9)
    t_df["_Screener_Rank"] = t_df["Ticker"].map(rank_map).fillna(999)
    t_df = t_df.sort_values(
        by=["Entry_Time", "_Tier_Priority", "_Screener_Rank", "Ticker"]
    ).reset_index(drop=True)

    t_df["Slot"] = np.arange(1, len(t_df) + 1)
    t_df["Net_PnL_Max1_50k"] = np.where(t_df["Slot"] <= MAX_DAILY_TRADES_CAP, t_df["Net_PnL_50k_1x"], 0.0).round(2)
    t_df["Active_WL_Size"] = len(active_watchlist)
    t_df.drop(columns=["_Per_Share_Gross", "_Tier_Priority", "_Screener_Rank"], inplace=True)
    return t_df


def run_walkforward_backtest(
    eval_dates: list,
    daily_map: dict,
    screener_trades_by_sym: dict,
    exec_trades_by_sym: dict | None = None,
    mode: str = "walkforward",
) -> tuple:
    exec_map = exec_trades_by_sym if exec_trades_by_sym is not None else screener_trades_by_sym
    weeks = {}
    for d_str in eval_dates:
        d_ts = pd.Timestamp(d_str)
        iso = d_ts.isocalendar()
        weeks.setdefault((iso.year, iso.week), []).append(d_str)

    active_wl = list(DEFAULT_WATCHLIST)
    ledger_parts = []
    week_logs = []

    for iso_key in sorted(weeks.keys()):
        sat_as_of = iso_week_saturday(iso_key[0], iso_key[1])
        wk_days = weeks[iso_key]

        if mode == "walkforward":
            top35 = run_stage1_as_of(daily_map, sat_as_of)
            finalists = list(dict.fromkeys(active_wl + top35))
            active_wl = run_stage2_as_of(finalists, screener_trades_by_sym, sat_as_of)
        else:
            active_wl = list(DEFAULT_WATCHLIST)

        week_logs.append({
            "Screener_Saturday": sat_as_of.strftime("%Y-%m-%d"),
            "Week_First_Day": wk_days[0],
            "Active_Count": len(active_wl),
            "Watchlist": ",".join(active_wl),
        })

        if not active_wl:
            continue

        for d_str in wk_days:
            day_df = score_day_trades_causally(d_str, active_wl, exec_map)
            if not day_df.empty:
                ledger_parts.append(day_df)

    ledger_df = pd.concat(ledger_parts, ignore_index=True) if ledger_parts else pd.DataFrame()
    wk_df = pd.DataFrame(week_logs)
    return ledger_df, wk_df


# ==============================================================================
# 6. REPORTING, QUORUM CALENDAR & GBM 5m NOISE CANARY
# ==============================================================================
def build_quorum_eval_dates(daily_map: dict, eval_start_str: str) -> list:
    """Requires a trading date to appear in >= 50% of loaded stocks (filters stray single-stock timestamps)."""
    if not daily_map:
        return []
    counts = Counter()
    for df in daily_map.values():
        for d_str in df.index.strftime("%Y-%m-%d").unique():
            if d_str >= eval_start_str:
                counts[d_str] += 1
    min_quorum = max(1, int(len(daily_map) * 0.50))
    return sorted(d for d, cnt in counts.items() if cnt >= min_quorum)


def pf_of(s: pd.Series) -> float:
    if s.empty:
        return 0.0
    gw = float(s[s > 0].sum())
    gl = float(abs(s[s <= 0].sum()))
    return round(gw / gl, 2) if gl > 0 else (9.9 if gw > 0 else 0.0)


def calc_tracker_stats(df: pd.DataFrame, pnl_col: str, gross_col: str, fees_col: str, slip_col: str) -> dict:
    if df.empty:
        return {"Trades": 0, "WR%": 0.0, "AvgR": 0.0, "GrPF": 0.0, "Gross₹": 0.0, "Fees₹": 0.0, "Slip₹": 0.0, "Net₹": 0.0, "NetPF": 0.0, "MaxDD₹": 0.0}
    daily_eq = df.groupby("Date")[pnl_col].sum().cumsum()
    dd = float((daily_eq - daily_eq.cummax()).min())
    return {
        "Trades": len(df),
        "WR%": round((df[pnl_col] > 0).mean() * 100.0, 1),
        "AvgR": round(float(df["Result_R"].mean()), 2),
        "GrPF": pf_of(df[gross_col]),
        "Gross₹": round(float(df[gross_col].sum()), 0),
        "Fees₹": round(float(df[fees_col].sum()), 0),
        "Slip₹": round(float(df[slip_col].sum()), 0),
        "Net₹": round(float(df[pnl_col].sum()), 0),
        "NetPF": pf_of(df[pnl_col]),
        "MaxDD₹": round(dd, 0),
    }


def run_gbm_5m_noise_canary(seed: int = 42) -> dict:
    """Zero-drift GBM walk-forward canary verifying Stage 1 + Stage 2 + Bot has zero lookahead."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2025-06-01", periods=155)
    times = [f"{(9*60 + 15 + 5*i)//60:02d}:{(9*60 + 15 + 5*i)%60:02d}" for i in range(70)]
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.strftime('%Y-%m-%d')} {t}") for d in bdays for t in times])

    daily_map, trades_map = {}, {}
    for i in range(15):
        sym = f"NOISE{i:02d}"
        r = rng.normal(0.0, 0.0038, len(idx))
        c = 1000.0 * np.exp(np.cumsum(r))
        o = np.roll(c, 1); o[0] = 1000.0
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.002, len(idx))))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.002, len(idx))))
        v = rng.lognormal(11.5, 0.6, len(idx))
        df5 = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)
        g = df5.copy(); g["D"] = g.index.normalize()
        daily_map[sym] = g.groupby("D").agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"))
        tr = simulate_orvwb_v6(df5, sym, "NSE", fill_mode="bar_close")
        if tr:
            trades_map[sym] = pd.DataFrame(tr)

    eval_dates = [d.strftime("%Y-%m-%d") for d in bdays[80:]]
    wf_df, _ = run_walkforward_backtest(eval_dates, daily_map, trades_map, mode="walkforward")
    slot1 = wf_df[wf_df["Slot"] <= MAX_DAILY_TRADES_CAP] if not wf_df.empty else pd.DataFrame()
    if slot1.empty:
        all_noise = pd.concat(trades_map.values(), ignore_index=True)
        all_noise = all_noise[all_noise["Date"] >= eval_dates[0]]
        return {"WF_Trades": 0, "Pool_Trades": len(all_noise), "Pool_GrPF": pf_of(all_noise["Gross_50k"]), "Pool_NetPF": pf_of(all_noise["Net_PnL_50k_1x"])}
    return {"WF_Trades": len(slot1), "WF_GrPF": pf_of(slot1["Gross_50k"]), "WF_NetPF": pf_of(slot1["Net_PnL_50k_1x"]), "AvgR": round(float(slot1["Result_R"].mean()), 2)}


def _emit_github_output(key: str, value: str):
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if gh_out:
        try:
            with open(gh_out, "a") as f:
                f.write(f"{key}={value}\n")
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Walk-Forward Paper-Parity Backtest of orvwb_bot.py + orvwb_screener.py")
    parser.add_argument("--eval-days", type=int, default=365, help="Evaluation window in calendar days (180 or 365)")
    parser.add_argument("--cache-dir", type=str, default=CACHE_DIR, help="Directory for 1d & epoch-bucket 5m cache")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    end_dt = now_ist - timedelta(days=1) if (now_ist.weekday() < 5 and now_ist.strftime("%H:%M") < "15:35") else now_ist
    eval_start_dt = end_dt - timedelta(days=args.eval_days)
    s1_start_dt = eval_start_dt - timedelta(days=STAGE1_LOOKBACK_DAYS + 20)
    s2_start_dt = eval_start_dt - timedelta(days=LOOKBACK_DAYS + 15)

    print(f"=== ORVWB v6 PAPER-TRADER PARITY WALK-FORWARD BACKTEST ({args.eval_days}d EVAL) ===")
    print("Rules: 09:30-10:20 IST Entries | 15:00 IST CAS Exit | Saturday 99d Screener (NSE-only, ₹50k Gate, No Fallback)")
    print(f"Eval Window: {eval_start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')} | 5m Warmup From: {s2_start_dt.strftime('%Y-%m-%d')}\n")

    session_box = [get_angel_session()]
    limiter = SmartAPIRateLimiter(max_per_min=36, min_spacing=1.65)
    try:
        tokens = load_nse_token_map(INSTITUTIONAL_UNIVERSE)
        print(f"Mapped {len(tokens)}/{len(INSTITUTIONAL_UNIVERSE)} NSE-EQ tokens.")

        print("\n--- Step 1: Loading/Fetching 1D Candles for Stage 1 Weekly Screener ---")
        daily_map = {}
        for idx, sym in enumerate(INSTITUTIONAL_UNIVERSE, 1):
            tok = tokens.get(sym)
            if not tok:
                continue
            df_1d = load_or_fetch_daily(session_box, limiter, sym, tok, s1_start_dt, end_dt, args.cache_dir)
            if not df_1d.empty:
                daily_map[sym] = df_1d
            if idx % 35 == 0 or idx == len(INSTITUTIONAL_UNIVERSE):
                print(f"  1D progress: {idx}/{len(INSTITUTIONAL_UNIVERSE)} loaded ({len(daily_map)} valid, api_calls={limiter.total_calls})")

        eval_start_str = eval_start_dt.strftime("%Y-%m-%d")
        eval_dates = build_quorum_eval_dates(daily_map, eval_start_str)
        if len(eval_dates) < 20:
            raise RuntimeError(f"Insufficient quorum trading days ({len(eval_dates)}).")

        sat_dates = []
        seen_wk = set()
        for d_str in eval_dates:
            iso = pd.Timestamp(d_str).isocalendar()
            ik = (iso.year, iso.week)
            if ik not in seen_wk:
                seen_wk.add(ik)
                sat_dates.append(iso_week_saturday(ik[0], ik[1]))

        needed_5m_syms = set(DEFAULT_WATCHLIST)
        for sat_dt in sat_dates:
            needed_5m_syms.update(run_stage1_as_of(daily_map, sat_dt))
        needed_5m_list = sorted(s for s in needed_5m_syms if s in tokens)

        print(f"\n--- Step 2: Fetching 5m Candles ONLY for {len(needed_5m_list)} Unique Stage-1 Finalists ({len(sat_dates)} Weeks) ---")
        trades_close_by_sym = {}
        trades_nextopen_by_sym = {}
        for idx, sym in enumerate(needed_5m_list, 1):
            df_5m = load_or_fetch_5m(session_box, limiter, sym, tokens[sym], s2_start_dt, end_dt, args.cache_dir)
            if not df_5m.empty:
                tr_c = simulate_orvwb_v6(df_5m, sym, "NSE", fill_mode="bar_close")
                if tr_c:
                    trades_close_by_sym[sym] = pd.DataFrame(tr_c)
                tr_o = simulate_orvwb_v6(df_5m, sym, "NSE", fill_mode="next_open")
                if tr_o:
                    trades_nextopen_by_sym[sym] = pd.DataFrame(tr_o)
            if idx % 15 == 0 or idx == len(needed_5m_list):
                print(f"  5m progress: {idx}/{len(needed_5m_list)} simulated ({len(trades_close_by_sym)} with trades, api_calls={limiter.total_calls})")

        wf_df, wf_weeks = run_walkforward_backtest(eval_dates, daily_map, trades_close_by_sym, mode="walkforward")
        wf_no_df, _ = run_walkforward_backtest(eval_dates, daily_map, trades_close_by_sym, exec_trades_by_sym=trades_nextopen_by_sym, mode="walkforward")
        st_df, _ = run_walkforward_backtest(eval_dates, daily_map, trades_close_by_sym, mode="static_default")

        wf_slot1 = wf_df[wf_df["Slot"] <= MAX_DAILY_TRADES_CAP].copy() if not wf_df.empty else pd.DataFrame()
        wf_no_slot1 = wf_no_df[wf_no_df["Slot"] <= MAX_DAILY_TRADES_CAP].copy() if not wf_no_df.empty else pd.DataFrame()
        st_slot1 = st_df[st_df["Slot"] <= MAX_DAILY_TRADES_CAP].copy() if not st_df.empty else pd.DataFrame()

        if not wf_df.empty:
            wf_df.to_csv("ORVWB_PaperParity_WF_Ledger.csv", index=False)
        if not wf_weeks.empty:
            wf_weeks.to_csv("ORVWB_PaperParity_Weekly_Watchlists.csv", index=False)
        if not st_df.empty:
            st_df.to_csv("ORVWB_Static_Default10_Ledger.csv", index=False)

        stand_down_wks = int((wf_weeks["Active_Count"] == 0).sum()) if not wf_weeks.empty else 0
        avg_wl_sz = float(wf_weeks["Active_Count"].mean()) if not wf_weeks.empty else 0.0
        min_wl = int(wf_weeks["Active_Count"].min()) if not wf_weeks.empty else 0
        max_wl = int(wf_weeks["Active_Count"].max()) if not wf_weeks.empty else 0
        print(f"\n================ 1. WEEKLY SATURDAY SCREENER DIAGNOSTICS ({len(wf_weeks)} WEEKS) ================")
        print(f"Eval Trading Days: {len(eval_dates)} ({eval_dates[0]} to {eval_dates[-1]}) | Total SmartAPI Calls: {limiter.total_calls}")
        print(f"Avg Passing NSE Stocks / Week: {avg_wl_sz:.2f} | Stand-Down Weeks (0 PASS): {stand_down_wks}/{len(wf_weeks)} | Min/Max: {min_wl} / {max_wl}")

        score_rows = [
            {"Tracker": "WF_Screener: Max 1/d @ ₹50k (Bot Parity)", **calc_tracker_stats(wf_slot1, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "WF_Screener: Max 1/d @ ₹50k (NextOpen)",   **calc_tracker_stats(wf_no_slot1, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "WF_Screener: All Signals @ ₹50k",          **calc_tracker_stats(wf_df, "Net_PnL_50k_1x", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "WF_Screener: All Signals @ ₹1L Adap",      **calc_tracker_stats(wf_df, "Net_PnL_INR", "Gross_Adap", "Fees_Adap", "Slip_Adap")},
            {"Tracker": "Static_Def10: Max 1/d @ ₹50k 1x",          **calc_tracker_stats(st_slot1, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "Static_Def10: All Signals @ ₹50k",         **calc_tracker_stats(st_df, "Net_PnL_50k_1x", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "Static_Def10: All Signals @ ₹1L Adap",     **calc_tracker_stats(st_df, "Net_PnL_INR", "Gross_Adap", "Fees_Adap", "Slip_Adap")},
        ]
        cols = ["Tracker", "Trades", "WR%", "AvgR", "GrPF", "Gross₹", "Fees₹", "Slip₹", "Net₹", "NetPF", "MaxDD₹"]
        print("\n================ 2. PAPER-PARITY SCORECARD (WALK-FORWARD vs STATIC DEFAULT 10) ================")
        print(pd.DataFrame(score_rows)[cols].to_string(index=False))

        split_date = eval_dates[len(eval_dates) // 2]
        split_rows = []
        for lbl, sub_df, pcol in [
            ("WF_Screener Max1 @ 50k (Parity)", wf_slot1, "Net_PnL_Max1_50k"),
            ("WF_Screener Max1 @ 50k (NextOpen)", wf_no_slot1, "Net_PnL_Max1_50k"),
            ("WF_Screener All @ 50k", wf_df, "Net_PnL_50k_1x"),
            ("Static_Def10 Max1 @ 50k", st_slot1, "Net_PnL_Max1_50k"),
        ]:
            if sub_df.empty:
                continue
            p1 = sub_df[sub_df["Date"] < split_date]
            p2 = sub_df[sub_df["Date"] >= split_date]
            ex3 = sub_df.sort_values(pcol, ascending=False).iloc[3:] if len(sub_df) > 3 else pd.DataFrame()
            split_rows.append({
                "Tracker": lbl,
                "H1_N": len(p1), "H1_NetPF": pf_of(p1[pcol]), "H1_Net₹": round(float(p1[pcol].sum()), 0),
                "H2_N": len(p2), "H2_NetPF": pf_of(p2[pcol]), "H2_Net₹": round(float(p2[pcol].sum()), 0),
                "ex3_NetPF": pf_of(ex3[pcol]) if not ex3.empty else 0.0,
                "ex3_Net₹": round(float(ex3[pcol].sum()), 0) if not ex3.empty else 0.0,
            })
        if split_rows:
            print(f"\n================ 3. HALF-SAMPLE STABILITY (SPLIT: {split_date}) & EX-TOP 3 CHECK ================")
            print(pd.DataFrame(split_rows).to_string(index=False))

        if not wf_slot1.empty:
            print("\n================ 4. WALK-FORWARD MAX 1/DAY (@ ₹50k PARITY) BY SIDE & EXIT STATUS ================")
            side_rows = []
            for s_name, grp in wf_slot1.groupby("Side"):
                st = calc_tracker_stats(grp, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")
                side_rows.append({"Side": s_name, "Trades": st["Trades"], "WR%": st["WR%"], "AvgR": st["AvgR"], "Gross₹": st["Gross₹"], "Net₹": st["Net₹"], "NetPF": st["NetPF"]})
            print(pd.DataFrame(side_rows).to_string(index=False))

            print("\n--- By Exit Status ---")
            stat_rows = []
            for st_name, grp in wf_slot1.groupby("Status"):
                st = calc_tracker_stats(grp, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")
                stat_rows.append({"Status": st_name, "Trades": st["Trades"], "Share%": round(len(grp)/len(wf_slot1)*100.0, 1), "AvgR": st["AvgR"], "Gross₹": st["Gross₹"], "Net₹": st["Net₹"]})
            print(pd.DataFrame(stat_rows).to_string(index=False))

            print("\n--- By Monthly Net P&L (Max 1/d @ ₹50k Parity) ---")
            m_df = wf_slot1.copy()
            m_df["Month"] = m_df["Date"].str.slice(0, 7)
            m_rows = []
            for mo, grp in m_df.groupby("Month"):
                m_rows.append({
                    "Month": mo, "Trades": len(grp),
                    "WR%": round((grp["Net_PnL_Max1_50k"] > 0).mean() * 100.0, 1),
                    "Gross₹": round(float(grp["Gross_50k"].sum()), 0),
                    "Cost₹": round(float((grp["Fees_50k"] + grp["Slip_50k"]).sum()), 0),
                    "Net₹": round(float(grp["Net_PnL_Max1_50k"].sum()), 0),
                })
            print(pd.DataFrame(m_rows).to_string(index=False))

        print("\n================ 5. GBM 5m WALK-FORWARD NOISE CANARY (EXPECT NetPF <= 1.05) ================")
        canary = run_gbm_5m_noise_canary()
        print(pd.DataFrame([{"Strategy": "ORVWB_PaperParity_Canary", **canary}]).to_string(index=False))
    finally:
        _emit_github_output("api_calls", str(limiter.total_calls))


if __name__ == "__main__":
    main()
