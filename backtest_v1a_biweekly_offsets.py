import argparse
import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

LIQ_ANNUAL = 0.065
LIQ_DAILY = (1.0 + LIQ_ANNUAL) ** (1.0 / 252.0) - 1.0
TOP_N = 10
HOLD_N = 20
TARGET_VOL = 0.18
MIN_EXP = 0.25
MAX_EXP = 1.00
VOL_FLOOR = 0.10


def load_nifty500_symbols(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path)
    sym_col = next(c for c in df.columns if c.strip().lower() == "symbol")
    syms = (
        df[sym_col]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .unique()
        .tolist()
    )
    return [f"{s}.NS" if not s.endswith(".NS") else s for s in syms]


def download_prices(symbols: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
    all_syms = sorted(set(symbols + ["NIFTYBEES.NS"]))
    print(f"Downloading {len(symbols)} NIFTY 500 symbols + NIFTYBEES...")
    chunks = []
    chunk_size = 100
    for i in range(0, len(all_syms), chunk_size):
        batch = all_syms[i : i + chunk_size]
        raw = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1)
        else:
            close = raw[["Close"]].rename(columns={"Close": batch[0]}) if "Close" in raw.columns else raw
        chunks.append(close)

    prices = pd.concat(chunks, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    prices = prices.ffill(limit=5)

    if "NIFTYBEES.NS" not in prices.columns:
        raise RuntimeError("NIFTYBEES.NS failed to download.")

    nifty = prices["NIFTYBEES.NS"].dropna()
    eq = prices.drop(columns=["NIFTYBEES.NS"]).reindex(nifty.index)
    valid_cols = eq.columns[eq.notna().sum() >= 260]
    eq = eq[valid_cols]
    print(f"Loaded {eq.shape[1]} equity series ({eq.index[0].date()} to {eq.index[-1].date()}).")
    return eq, nifty


def precompute(eq: pd.DataFrame, nifty: pd.Series):
    daily_ret = eq.pct_change()
    vol6 = daily_ret.rolling(126, min_periods=90).std() * np.sqrt(252.0)
    ret6 = eq.shift(5) / eq.shift(126) - 1.0
    ret12 = eq.shift(5) / eq.shift(252) - 1.0
    score = (0.5 * ret6 + 0.5 * ret12) / vol6.clip(lower=VOL_FLOOR)
    nifty_sma200 = nifty.rolling(200, min_periods=200).mean()
    return daily_ret, vol6, score, nifty_sma200


def compute_metrics(nav: pd.Series, total_turnover: float) -> dict:
    rets = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    dd = nav / nav.cummax() - 1.0
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    sharpe = (rets.mean() / rets.std()) * np.sqrt(252.0) if rets.std() > 0 else np.nan
    return {
        "cagr": cagr * 100.0,
        "max_dd": max_dd * 100.0,
        "calmar": calmar,
        "sharpe": sharpe,
        "turn_yr": total_turnover / years,
    }


def run_sim(
    eq: pd.DataFrame,
    nifty: pd.Series,
    daily_ret: pd.DataFrame,
    vol6: pd.DataFrame,
    score: pd.DataFrame,
    nifty_sma200: pd.Series,
    rebal_indices: set[int],
    start_idx: int,
    fee_bps: float,
) -> tuple[pd.Series, float]:
    dates = eq.index
    n = len(dates)
    equity = 1.0
    weights: dict[str, float] = {}
    nav_vals = np.full(n - start_idx, np.nan)
    nav_vals[0] = equity
    total_turnover = 0.0

    ret_np = daily_ret.to_numpy()
    col_to_idx = {c: i for i, c in enumerate(eq.columns)}

    for t in range(start_idx + 1, n):
        eq_w_sum = sum(weights.values())
        liq_w = max(0.0, 1.0 - eq_w_sum)

        port_ret = liq_w * LIQ_DAILY
        new_weights: dict[str, float] = {}
        for sym, w in weights.items():
            r = ret_np[t, col_to_idx[sym]]
            if not np.isfinite(r):
                r = 0.0
            port_ret += w * r
            new_weights[sym] = w * (1.0 + r)

        equity *= 1.0 + port_ret
        denom = 1.0 + port_ret
        if denom > 0:
            weights = {s: w / denom for s, w in new_weights.items()}
        else:
            weights = {}

        if t in rebal_indices:
            if pd.isna(nifty_sma200.iloc[t]) or nifty.iloc[t] <= nifty_sma200.iloc[t]:
                target_weights: dict[str, float] = {}
            else:
                sc_row = score.iloc[t]
                v_row = vol6.iloc[t]
                p_row = eq.iloc[t]
                valid = sc_row.notna() & (sc_row > 0) & v_row.notna() & p_row.notna()
                ranked = sc_row[valid].sort_values(ascending=False)

                top20 = set(ranked.index[:HOLD_N])
                selected = [s for s in weights.keys() if s in top20]
                for s in ranked.index:
                    if len(selected) >= TOP_N:
                        break
                    if s not in selected:
                        selected.append(s)

                if selected:
                    inv_v = np.array([1.0 / max(float(v_row[s]), VOL_FLOOR) for s in selected])
                    raw_w = inv_v / inv_v.sum()

                    sel_idx = [col_to_idx[s] for s in selected]
                    win = np.nan_to_num(ret_np[max(0, t - 62) : t + 1, sel_idx], nan=0.0)
                    b_ret = win @ raw_w
                    b_vol = float(np.std(b_ret, ddof=1) * np.sqrt(252.0)) if len(b_ret) > 10 else TARGET_VOL
                    exp = float(np.clip(TARGET_VOL / max(b_vol, 0.05), MIN_EXP, MAX_EXP))
                    target_weights = {s: float(w * exp) for s, w in zip(selected, raw_w)}
                else:
                    target_weights = {}

            all_s = set(weights.keys()) | set(target_weights.keys())
            eq_trade = sum(abs(target_weights.get(s, 0.0) - weights.get(s, 0.0)) for s in all_s)
            cost = eq_trade * (fee_bps / 10000.0)
            equity *= 1.0 - cost
            total_turnover += eq_trade * 0.5
            weights = target_weights

        nav_vals[t - start_idx] = equity

    nav = pd.Series(nav_vals, index=dates[start_idx:])
    return nav, total_turnover


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="ind_nifty500list.csv")
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2026-12-23")
    parser.add_argument("--oos-start", default="2025-01-01")
    args = parser.parse_args()

    symbols = load_nifty500_symbols(args.csv)
    eq, nifty = download_prices(symbols, args.start, args.end)
    daily_ret, vol6, score, nifty_sma200 = precompute(eq, nifty)

    start_idx = 255
    dates = eq.index

    # Monthly rebalance: first trading day of each month
    month_change = dates.to_period("M") != pd.Series(dates.to_period("M")).shift(1).values
    monthly_rebal = {i for i in range(start_idx, len(dates)) if month_change[i]}

    configs = [("BASE_V1A", monthly_rebal)]
    for offset in range(10):
        biweekly_rebal = {i for i in range(start_idx, len(dates)) if (i - start_idx) % 10 == offset}
        configs.append((f"OFFSET_{offset}", biweekly_rebal))

    rows = []
    for name, rebal_set in configs:
        nav20, turn20 = run_sim(eq, nifty, daily_ret, vol6, score, nifty_sma200, rebal_set, start_idx, 20.0)
        nav40, _ = run_sim(eq, nifty, daily_ret, vol6, score, nifty_sma200, rebal_set, start_idx, 40.0)

        m20 = compute_metrics(nav20, turn20)
        m40 = compute_metrics(nav40, turn20)
        oos_nav = nav20.loc[nav20.index >= pd.Timestamp(args.oos_start)]
        moos = compute_metrics(oos_nav, 0.0) if len(oos_nav) > 20 else {"cagr": np.nan, "max_dd": np.nan}

        rows.append(
            {
                "Variant": name,
                "CAGR%": round(m20["cagr"], 2),
                "MaxDD%": round(m20["max_dd"], 2),
                "Calmar": round(m20["calmar"], 2),
                "Sharpe": round(m20["sharpe"], 2),
                "Turn/Yr": round(m20["turn_yr"], 2),
                "40bps%": round(m40["cagr"], 2),
                "OOS%": round(moos["cagr"], 2),
                "OOS_DD%": round(moos["max_dd"], 2),
            }
        )

    res = pd.DataFrame(rows)
    base = res.iloc[0]
    offs = res.iloc[1:]

    calmar_wins = int((offs["Calmar"] > base["Calmar"]).sum())
    stress_wins = int((offs["40bps%"] > base["40bps%"]).sum())
    dd_wins = int((offs["MaxDD%"] > base["MaxDD%"]).sum())

    med_cagr = offs["CAGR%"].median()
    min_cagr = offs["CAGR%"].min()
    max_cagr = offs["CAGR%"].max()
    med_dd = offs["MaxDD%"].median()
    worst_dd = offs["MaxDD%"].min()
    med_calmar = offs["Calmar"].median()
    min_calmar = offs["Calmar"].min()
    med_40 = offs["40bps%"].median()
    med_oos = offs["OOS%"].median()

    passed = (
        calmar_wins >= 8
        and stress_wins >= 8
        and worst_dd >= base["MaxDD%"] - 2.0
        and med_oos >= base["OOS%"] - 0.5
    )
    verdict = "PASS - PROMOTE BIWEEKLY" if passed else "FAIL - TIMING LUCK / KEEP MONTHLY"

    report = []
    report.append("=== TOP10_BIWEEKLY 10-OFFSET ROBUSTNESS TEST ===")
    report.append(res.to_string(index=False))
    report.append("")
    report.append("--- OFFSET DISTRIBUTION (0..9) VS BASE_V1A ---")
    report.append(f"CAGR%     : Median {med_cagr:.2f}% | Range [{min_cagr:.2f}% .. {max_cagr:.2f}%] vs Base {base['CAGR%']:.2f}%")
    report.append(f"MaxDD%    : Median {med_dd:.2f}% | Worst {worst_dd:.2f}% vs Base {base['MaxDD%']:.2f}%")
    report.append(f"Calmar    : Median {med_calmar:.2f} | Min {min_calmar:.2f} vs Base {base['Calmar']:.2f} ({calmar_wins}/10 beat base)")
    report.append(f"40bps%    : Median {med_40:.2f}% vs Base {base['40bps%']:.2f}% ({stress_wins}/10 beat base)")
    report.append(f"OOS 25-26 : Median {med_oos:.2f}% vs Base {base['OOS%']:.2f}%")
    report.append(f"MaxDD Wins: {dd_wins}/10 shallower than Base")
    report.append(f"VERDICT   : {verdict}")

    out_text = "\n".join(report)
    print("\n" + out_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("```text\n" + out_text + "\n```\n")


if __name__ == "__main__":
    main()
