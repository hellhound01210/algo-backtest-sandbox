#!/usr/bin/env python3
"""
NSE Historical F&O Membership Builder (for sanket_ra_backtester.py)
Parses Legacy Bhavcopies, UDiFF Bhavcopies (.csv/.zip), and fo_mktlots.csv.
"""

from __future__ import annotations

import argparse
import io
import re
import tempfile
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd


INDEX_SYMBOLS: Set[str] = {
    "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50",
    "NIFTYIT", "INDIAVIX", "SENSEX", "BANKEX", "SENSEX50",
}
BANNER_MARKERS: Tuple[str, ...] = ("SYMBOL", "DERIVATIVES ON", "UNDERLYING", "INDEX")


def normalize_symbol(raw: str, alias_map: Optional[Dict[str, str]] = None) -> str:
    s = str(raw).strip().upper()
    if s.endswith("-EQ"):
        s = s[:-3]
    return alias_map[s] if (alias_map and s in alias_map) else s


def load_alias_map(path: Optional[str | Path]) -> Dict[str, str]:
    if not path:
        return {}
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"old_symbol", "new_symbol"}.issubset(df.columns):
        raise ValueError("Alias map CSV must contain columns: old_symbol, new_symbol")
    return {
        normalize_symbol(o): normalize_symbol(n)
        for o, n in zip(df["old_symbol"], df["new_symbol"])
        if pd.notna(o) and pd.notna(n)
    }


def extract_date_from_filename(filename: str) -> Optional[date]:
    stem = Path(filename).stem
    for pattern, mode in (
        (r"(20\d{2})[-_](\d{2})[-_](\d{2})", "ymd"),
        (r"(20\d{2})(\d{2})(\d{2})", "ymd"),
        (r"(\d{2})([A-Za-z]{3})(20\d{2})", "dmy"),
        (r"(20\d{2})[-_](\d{2})(?!\d)", "ym"),
    ):
        m = re.search(pattern, stem)
        if not m:
            continue
        if mode == "ymd":
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if mode == "dmy":
            try:
                return datetime.strptime(f"{m.group(1)}{m.group(2).title()}{m.group(3)}", "%d%b%Y").date()
            except ValueError:
                continue
        if mode == "ym":
            return date(int(m.group(1)), int(m.group(2)), 1)
    return None


def _parse_single_csv_buffer(buf: io.BytesIO | Path, source_name: str, alias_map: Dict[str, str]) -> List[Tuple[date, str]]:
    df = pd.read_csv(buf, dtype=str, skipinitialspace=True)
    if df.empty:
        return []
    raw_cols = [str(c).strip() for c in df.columns]
    df.columns = raw_cols
    upper_map = {c.upper(): c for c in raw_cols}

    # Format 1: UDiFF NSE F&O Bhavcopy (post-July 2024)
    if "FININSTRMTP" in upper_map and "TCKRSYMB" in upper_map:
        tp_col, sym_col = upper_map["FININSTRMTP"], upper_map["TCKRSYMB"]
        dt_col = upper_map.get("TRADDT") or upper_map.get("BIZDT")
        stk = df[df[tp_col].str.strip().str.upper().isin(["STF", "STO"])].copy()
        if stk.empty:
            return []
        if dt_col:
            dts = pd.to_datetime(stk[dt_col].str.strip(), format="mixed", errors="coerce").dt.date
        else:
            f_dt = extract_date_from_filename(source_name)
            if f_dt is None:
                raise ValueError(f"Cannot determine trade date for UDiFF file: {source_name}")
            dts = pd.Series([f_dt] * len(stk), index=stk.index)
        out: Set[Tuple[date, str]] = set()
        for d_val, s_val in zip(dts, stk[sym_col]):
            if pd.notna(d_val) and pd.notna(s_val):
                sym = normalize_symbol(s_val, alias_map)
                if sym and sym not in INDEX_SYMBOLS:
                    out.add((d_val, sym))
        return sorted(out)

    # Format 2: Legacy NSE F&O Bhavcopy (pre-July 2024)
    if "INSTRUMENT" in upper_map and "SYMBOL" in upper_map:
        inst_col, sym_col, dt_col = upper_map["INSTRUMENT"], upper_map["SYMBOL"], upper_map.get("TIMESTAMP")
        stk = df[df[inst_col].str.strip().str.upper().isin(["FUTSTK", "OPTSTK"])].copy()
        if stk.empty:
            return []
        if dt_col:
            dts = pd.to_datetime(stk[dt_col].str.strip(), format="mixed", errors="coerce").dt.date
        else:
            f_dt = extract_date_from_filename(source_name)
            if f_dt is None:
                raise ValueError(f"Cannot determine trade date for legacy bhavcopy: {source_name}")
            dts = pd.Series([f_dt] * len(stk), index=stk.index)
        out = set()
        for d_val, s_val in zip(dts, stk[sym_col]):
            if pd.notna(d_val) and pd.notna(s_val):
                sym = normalize_symbol(s_val, alias_map)
                if sym and sym not in INDEX_SYMBOLS:
                    out.add((d_val, sym))
        return sorted(out)

    # Format 3: NSE fo_mktlots.csv
    if "SYMBOL" in upper_map:
        sym_col = upper_map["SYMBOL"]
        f_dt = extract_date_from_filename(source_name)
        if f_dt is None:
            raise ValueError(f"fo_mktlots '{source_name}' needs YYYYMMDD or YYYY_MM in filename.")
        out = set()
        for s_val in df[sym_col].dropna():
            cleaned = str(s_val).strip().upper()
            if not cleaned or " " in cleaned or any(cleaned.startswith(b) for b in BANNER_MARKERS):
                continue
            sym = normalize_symbol(cleaned, alias_map)
            if sym and sym not in INDEX_SYMBOLS:
                out.add((f_dt, sym))
        return sorted(out)

    raise ValueError(f"Unrecognized NSE F&O schema in '{source_name}'. Columns: {raw_cols[:8]}")


def parse_input_folder(input_dir: str | Path, alias_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    folder = Path(input_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Input directory not found: {folder}")
    aliases = alias_map or {}
    records: Set[Tuple[date, str]] = set()
    files_parsed = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".csv":
            records.update(_parse_single_csv_buffer(path, path.name, aliases))
            files_parsed += 1
        elif suffix == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".csv") and not member.startswith("__MACOSX"):
                        with zf.open(member) as f_obj:
                            records.update(_parse_single_csv_buffer(io.BytesIO(f_obj.read()), Path(member).name or path.name, aliases))
                            files_parsed += 1
    if files_parsed == 0:
        raise FileNotFoundError(f"No .csv or .zip files found under {folder}")
    return pd.DataFrame(sorted(records), columns=["date", "symbol"])


def compress_snapshots_to_intervals(snap_df: pd.DataFrame) -> pd.DataFrame:
    if snap_df.empty:
        return pd.DataFrame(columns=["symbol", "start_date", "end_date"])
    all_dates = sorted(snap_df["date"].unique())
    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    last_pos = len(all_dates) - 1
    intervals: List[Dict[str, object]] = []
    for sym, g in snap_df.groupby("symbol"):
        positions = sorted({date_to_pos[d] for d in g["date"]})
        run_start = run_prev = positions[0]
        for pos in positions[1:]:
            if pos == run_prev + 1:
                run_prev = pos
            else:
                intervals.append({"symbol": sym, "start_date": all_dates[run_start], "end_date": all_dates[run_prev]})
                run_start = run_prev = pos
        intervals.append({"symbol": sym, "start_date": all_dates[run_start], "end_date": "" if run_prev == last_pos else all_dates[run_prev]})
    return pd.DataFrame(intervals).sort_values(["symbol", "start_date"]).reset_index(drop=True)


def run_demo() -> None:
    with tempfile.TemporaryDirectory(prefix="nse_fno_demo_") as tmp:
        root = Path(tmp)
        (root / "fo02APR2024bhav.csv").write_text(
            "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,TIMESTAMP\n"
            "FUTIDX,NIFTY,25-Apr-2024,0,XX,02-APR-2024\n"
            "FUTSTK,RELIANCE,25-Apr-2024,0,XX,02-APR-2024\n"
            "OPTSTK,ZOMATO,25-Apr-2024,180,CE,02-APR-2024\n"
            "FUTSTK,IDEA,25-Apr-2024,0,XX,02-APR-2024\n",
            encoding="utf-8",
        )
        udiff_csv = (
            "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb\n"
            "2025-04-02,2025-04-02,FO,NSE,IDF,BANKNIFTY\n"
            "2025-04-02,2025-04-02,FO,NSE,STF,RELIANCE\n"
            "2025-04-02,2025-04-02,FO,NSE,STO,ETERNAL\n"
            "2025-04-02,2025-04-02,FO,NSE,STF,INFY\n"
        )
        with zipfile.ZipFile(root / "BhavCopy_NSE_FO_0_0_0_20250402_F_0000.csv.zip", "w") as zf:
            zf.writestr("BhavCopy_NSE_FO_0_0_0_20250402_F_0000.csv", udiff_csv)
        (root / "fo_mktlots_2026_04.csv").write_text(
            "UNDERLYING,SYMBOL,APR-26\nDerivatives on Individual Securities,Symbol,\n"
            "NIFTY 50,NIFTY,65\nReliance Industries,RELIANCE,500\nEternal Limited,ETERNAL,2000\n"
            "Infosys Limited,INFY,400\nVodafone Idea,IDEA,40000\n",
            encoding="utf-8",
        )
        snap = parse_input_folder(root, alias_map={"ZOMATO": "ETERNAL"})
        intervals = compress_snapshots_to_intervals(snap)
        print(snap.to_string(index=False))
        print("\n" + intervals.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description="Build nse_fno_history.csv from NSE F&O bhavcopies / fo_mktlots")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", type=str)
    src.add_argument("--demo", action="store_true")
    p.add_argument("--output", type=str, default="nse_fno_history.csv")
    p.add_argument("--format", choices=["snapshot", "interval"], default="snapshot")
    p.add_argument("--alias-map", type=str, default=None)
    args = p.parse_args()
    if args.demo:
        run_demo()
        return
    snap_df = parse_input_folder(args.input_dir, alias_map=load_alias_map(args.alias_map))
    out_df = compress_snapshots_to_intervals(snap_df) if args.format == "interval" else snap_df
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df):,} rows ({out_df['symbol'].nunique()} unique F&O stocks) to {out_path}")


if __name__ == "__main__":
    main()
