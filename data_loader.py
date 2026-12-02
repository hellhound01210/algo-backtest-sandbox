from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from config import HarnessConfig
from cost_sizing import get_nse_tick_size

IST = "Asia/Kolkata"
REQUIRED_COLS = ("datetime", "open", "high", "low", "close", "volume")


@dataclass
class SymbolDayData:
    symbol: str
    day: date
    df_1m: pd.DataFrame          # Indexed by IST pd.Timestamp
    tick_size: float             # Monthly-review tick from prior month-end close
    # Strictly causal T-1 features
    prev_close: float
    pdh: float
    pdl: float
    high_5d: float
    low_5d: float
    high_20d: float
    low_20d: float
    atr_14: float
    adr_20: float
    vol_or_med_20: float
    turnover_med_20: float
    # Opening Range metrics locked at 09:30:00 IST
    or_open: float
    or_high: float
    or_low: float
    or_close: float
    or_vol: float
    vwap_0930: float
    or_complete: bool


@dataclass
class MarketDay:
    day: date
    symbols: dict[str, SymbolDayData]


def _read_symbol_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")

    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")

    df = df[list(REQUIRED_COLS)].copy()
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.loc[dt.notna()].copy()
    dt = dt.loc[dt.notna()]

    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(IST)
    else:
        dt = dt.dt.tz_convert(IST)

    df["datetime"] = dt
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").set_index("datetime")
    return df


def _wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    split_mask: pd.Series | None = None,
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    if split_mask is not None and split_mask.any():
        # Mask unadjusted overnight split jumps to intraday range so EWM ATR stays uncontaminated
        tr = tr.where(~split_mask, high - low)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def resample_ohlcv(df_1m: pd.DataFrame, rule: str = "5min") -> pd.DataFrame:
    """Causal intraday resampler anchored at 09:15 IST (right-labeled bar close timestamp)."""
    agg = df_1m.resample(rule, origin="start_day", offset="15min", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return agg.dropna(subset=["open", "high", "low", "close"])


def load_nifty_1m_cache(
    cache_dir: str | Path,
    cfg: HarnessConfig,
    tick_overrides: dict[str, float] | None = None,
    split_quarantine_days: int = 20,
) -> list[MarketDay]:
    """
    Loads per-symbol 1-minute cache files (.parquet/.csv) matching fetch_smartapi_1m_cache.py,
    filters truncated sessions (market-wide and per-symbol), preserves partial-day NaN calendar slots
    so T+1 PDH/PDL never pull stale data, quarantines >25% split discontinuities, and builds
    strictly causal T-1 features.
    """
    cache_path = Path(cache_dir)
    files = sorted(
        p for p in cache_path.iterdir()
        if p.is_file() and p.suffix.lower() in (".parquet", ".csv") and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No .parquet or .csv files found in {cache_path}")

    raw_by_symbol: dict[str, pd.DataFrame] = {}
    day_bar_counts: dict[date, list[int]] = {}

    for path in files:
        sym = path.stem.replace("-EQ", "").upper()
        df = _read_symbol_file(path)
        tod = df.index.time
        df = df[(tod >= time(9, 15)) & (tod <= time(15, 29))]
        if df.empty:
            continue
        raw_by_symbol[sym] = df
        for d, grp in df.groupby(df.index.date):
            day_bar_counts.setdefault(d, []).append(len(grp))

    valid_days = {
        d for d, counts in day_bar_counts.items()
        if float(np.median(counts)) >= cfg.min_session_bars
    }
    if not valid_days:
        raise RuntimeError("No full trading sessions found after min_session_bars filter.")

    market_days_map: dict[date, dict[str, SymbolDayData]] = {}
    split_events: list[tuple[str, date, float]] = []

    for sym, df in raw_by_symbol.items():
        df = df[pd.Series(df.index.date, index=df.index).isin(valid_days)]
        if df.empty:
            continue

        daily_rows = []
        day_frames: dict[date, pd.DataFrame] = {}
        for d, grp in df.groupby(df.index.date):
            if len(grp) < cfg.min_session_bars:
                # Preserve calendar slot with NaN OHLC so next day's PDH/PDL/prev_close drop cleanly
                daily_rows.append(
                    {
                        "date": d,
                        "open": np.nan, "high": np.nan, "low": np.nan, "close": np.nan,
                        "volume": np.nan, "turnover": np.nan,
                        "or_open": np.nan, "or_high": np.nan, "or_low": np.nan,
                        "or_close": np.nan, "or_vol": np.nan, "vwap_0930": np.nan,
                        "or_complete": False,
                    }
                )
                continue

            day_frames[d] = grp
            t_idx = grp.index.time
            or_df = grp[(t_idx >= cfg.or_start) & (t_idx <= cfg.or_end)]
            or_complete = len(or_df) >= cfg.min_or_bars
            or_vol = float(or_df["volume"].sum()) if or_complete else np.nan
            if or_complete and or_vol > 0:
                typical = (or_df["high"] + or_df["low"] + or_df["close"]) / 3.0
                vwap_0930 = float((typical * or_df["volume"]).sum() / or_vol)
            elif or_complete:
                vwap_0930 = float(or_df["close"].iloc[-1])
            else:
                vwap_0930 = np.nan

            daily_rows.append(
                {
                    "date": d,
                    "open": float(grp["open"].iloc[0]),
                    "high": float(grp["high"].max()),
                    "low": float(grp["low"].min()),
                    "close": float(grp["close"].iloc[-1]),
                    "volume": float(grp["volume"].sum()),
                    "turnover": float((grp["close"] * grp["volume"]).sum()),
                    "or_open": float(or_df["open"].iloc[0]) if or_complete else np.nan,
                    "or_high": float(or_df["high"].max()) if or_complete else np.nan,
                    "or_low": float(or_df["low"].min()) if or_complete else np.nan,
                    "or_close": float(or_df["close"].iloc[-1]) if or_complete else np.nan,
                    "or_vol": or_vol,
                    "vwap_0930": vwap_0930,
                    "or_complete": or_complete,
                }
            )

        ddf = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
        if len(ddf) < 25:
            continue

        # Detect and quarantine >25% overnight corporate-action discontinuities (ffill handles preceding partial days)
        overnight_ret = (ddf["open"] / ddf["close"].ffill().shift(1) - 1.0).abs()
        split_mask = (overnight_ret > 0.25).fillna(False)
        quarantine = np.zeros(len(ddf), dtype=bool)
        for gap_idx in np.flatnonzero(split_mask.to_numpy()):
            split_events.append((sym, ddf.loc[gap_idx, "date"], float(overnight_ret.iloc[gap_idx])))
            end_q = min(len(ddf), gap_idx + split_quarantine_days + 1)
            quarantine[gap_idx:end_q] = True
        ddf["quarantined"] = quarantine

        # Strictly causal T-1 features (all shifted by 1 trading day)
        ddf["prev_close"] = ddf["close"].shift(1)
        ddf["pdh"] = ddf["high"].shift(1)
        ddf["pdl"] = ddf["low"].shift(1)
        ddf["high_5d"] = ddf["high"].rolling(5, min_periods=4).max().shift(1)
        ddf["low_5d"] = ddf["low"].rolling(5, min_periods=4).min().shift(1)
        ddf["high_20d"] = ddf["high"].rolling(20, min_periods=15).max().shift(1)
        ddf["low_20d"] = ddf["low"].rolling(20, min_periods=15).min().shift(1)
        ddf["atr_14"] = _wilder_atr(ddf["high"], ddf["low"], ddf["close"], 14, split_mask=split_mask).shift(1)
        ddf["adr_20"] = (ddf["high"] - ddf["low"]).rolling(20, min_periods=15).median().shift(1)
        ddf["vol_or_med_20"] = ddf["or_vol"].rolling(20, min_periods=15).median().shift(1)
        ddf["turnover_med_20"] = ddf["turnover"].rolling(20, min_periods=15).median().shift(1)

        # Prior calendar month-end close for NSE monthly tick slab review
        ym = pd.to_datetime(ddf["date"]).dt.to_period("M")
        month_last_close = ddf.groupby(ym)["close"].last().shift(1)
        ddf["prev_month_close"] = ym.map(month_last_close).fillna(ddf["prev_close"])

        required_causal = [
            "prev_close", "pdh", "pdl", "high_5d", "low_5d", "high_20d",
            "low_20d", "atr_14", "adr_20", "vol_or_med_20", "turnover_med_20",
        ]
        ddf = ddf.dropna(subset=required_causal)

        override_tick = tick_overrides.get(sym) if tick_overrides else None
        for row in ddf.itertuples(index=False):
            if not row.or_complete or row.quarantined:
                continue
            sdata = SymbolDayData(
                symbol=sym,
                day=row.date,
                df_1m=day_frames[row.date],
                tick_size=get_nse_tick_size(float(row.prev_month_close), override_tick),
                prev_close=float(row.prev_close),
                pdh=float(row.pdh),
                pdl=float(row.pdl),
                high_5d=float(row.high_5d),
                low_5d=float(row.low_5d),
                high_20d=float(row.high_20d),
                low_20d=float(row.low_20d),
                atr_14=float(row.atr_14),
                adr_20=float(row.adr_20),
                vol_or_med_20=float(row.vol_or_med_20),
                turnover_med_20=float(row.turnover_med_20),
                or_open=float(row.or_open),
                or_high=float(row.or_high),
                or_low=float(row.or_low),
                or_close=float(row.or_close),
                or_vol=float(row.or_vol),
                vwap_0930=float(row.vwap_0930),
                or_complete=True,
            )
            market_days_map.setdefault(row.date, {})[sym] = sdata

    if split_events:
        sample = ", ".join(f"{s}@{d} ({r*100:.1f}%)" for s, d, r in split_events[:5])
        warnings.warn(
            f"Quarantined {len(split_events)} overnight gap(s) > 25% for {split_quarantine_days} trading days "
            f"(examples: {sample}). Verify split adjustments in your SmartAPI cache.",
            RuntimeWarning,
        )

    return [MarketDay(day=d, symbols=market_days_map[d]) for d in sorted(market_days_map)]
