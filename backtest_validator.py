"""
backtest_validator.py
Zero-dependency (NumPy/Pandas + stdlib) anti-overfitting gatekeeper.
Covers:
  1. Gap-aware, conservative intrabar fills
  2. Martingale (zero-drift) OHLC noise canary generator
  3. Exact Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR)
  4. The Four Kill Switches (R-metrics, Outlier Removal, Friction/Delay, Neighbor Plateau)
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

_NORM = NormalDist(0.0, 1.0)
_EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# 1. GAP-AWARE & CONSERVATIVE EXECUTION HELPER
# ---------------------------------------------------------------------------
def gap_aware_exit(
    side: str,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop: float,
    target: float,
    slippage_bps: float = 5.0,
) -> tuple[Optional[str], Optional[float]]:
    """
    Checks whether a stop or target is triggered on a bar.
    - Models overnight/intrabar gap-through fills at bar_open.
    - Conservative tie-breaker: if both stop and target lie inside the same bar,
      assumes the stop was hit first.
    Returns: (exit_reason, fill_price) or (None, None) if still open.
    """
    slip = slippage_bps / 10_000.0
    side = side.lower()

    if side == "long":
        if bar_open <= stop:
            return "GAP_STOP", bar_open * (1.0 - slip)
        if bar_open >= target:
            return "GAP_TARGET", bar_open * (1.0 - slip)
        hit_stop = bar_low <= stop
        hit_target = bar_high >= target
        if hit_stop and hit_target:
            return "STOP_TIEBREAK", stop * (1.0 - slip)
        if hit_stop:
            return "STOP", stop * (1.0 - slip)
        if hit_target:
            return "TARGET", target * (1.0 - slip)
        return None, None

    elif side == "short":
        if bar_open >= stop:
            return "GAP_STOP", bar_open * (1.0 + slip)
        if bar_open <= target:
            return "GAP_TARGET", bar_open * (1.0 + slip)
        hit_stop = bar_high >= stop
        hit_target = bar_low <= target
        if hit_stop and hit_target:
            return "STOP_TIEBREAK", stop * (1.0 + slip)
        if hit_stop:
            return "STOP", stop * (1.0 + slip)
        if hit_target:
            return "TARGET", target * (1.0 + slip)
        return None, None

    raise ValueError("side must be 'long' or 'short'")


# ---------------------------------------------------------------------------
# 2. PURE-NOISE CANARY (DETECTS LOOKAHEAD & INDEXING BUGS)
# ---------------------------------------------------------------------------
def generate_noise_ohlc(real_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Generates a zero-arithmetic-drift Geometric Brownian Motion OHLC series
    preserving real volatility, overnight gap distribution, and wick ratios,
    while destroying all real predictability and serial correlation.
    """
    rng = np.random.default_rng(seed)
    n = len(real_df)
    if n < 10:
        raise ValueError("real_df needs at least 10 rows.")

    close = real_df["close"].to_numpy(dtype=float)
    open_ = real_df["open"].to_numpy(dtype=float)
    high = real_df["high"].to_numpy(dtype=float)
    low = real_df["low"].to_numpy(dtype=float)

    log_rets = np.diff(np.log(close))
    sigma = float(np.std(log_rets, ddof=1))

    # Zero arithmetic drift martingale: E[S_t] = S_0
    sim_log_rets = rng.normal(loc=-0.5 * sigma**2, scale=sigma, size=n)
    sim_log_rets[0] = 0.0
    sim_close = close[0] * np.exp(np.cumsum(sim_log_rets))

    # Bootstrap realistic gap and wick magnitudes independently
    gap_ratios = (open_[1:] / close[:-1]) - 1.0
    upper_wick = (high - np.maximum(open_, close)) / np.maximum(close, 1e-9)
    lower_wick = (np.minimum(open_, close) - low) / np.maximum(close, 1e-9)

    sampled_gaps = rng.choice(gap_ratios, size=n, replace=True)
    sampled_up = np.clip(rng.choice(upper_wick, size=n, replace=True), 0.0, 0.2)
    sampled_dn = np.clip(rng.choice(lower_wick, size=n, replace=True), 0.0, 0.2)

    sim_open = np.empty(n, dtype=float)
    sim_open[0] = close[0]
    sim_open[1:] = sim_close[:-1] * (1.0 + sampled_gaps[1:])

    body_hi = np.maximum(sim_open, sim_close)
    body_lo = np.minimum(sim_open, sim_close)
    sim_high = body_hi * (1.0 + sampled_up)
    sim_low = np.maximum(body_lo * (1.0 - sampled_dn), 1e-6)

    out = pd.DataFrame(
        {"open": sim_open, "high": sim_high, "low": sim_low, "close": sim_close},
        index=real_df.index,
    )
    if "volume" in real_df.columns:
        out["volume"] = rng.choice(real_df["volume"].to_numpy(), size=n, replace=True)
    return out


def run_noise_canary(
    real_df: pd.DataFrame,
    strategy_pf_fn: Callable[[pd.DataFrame], float],
    n_runs: int = 20,
    max_allowed_pf: float = 1.05,
    base_seed: int = 100,
) -> dict:
    """
    Runs your strategy callback on pure zero-drift noise series.
    If mean PF exceeds max_allowed_pf, suspect lookahead/indexing bugs.
    """
    pfs = []
    for i in range(n_runs):
        noise_df = generate_noise_ohlc(real_df, seed=base_seed + i)
        pf = float(strategy_pf_fn(noise_df))
        if np.isfinite(pf):
            pfs.append(pf)

    mean_pf = float(np.mean(pfs)) if pfs else 0.0
    return {
        "runs": len(pfs),
        "mean_noise_pf": mean_pf,
        "max_noise_pf": float(np.max(pfs)) if pfs else 0.0,
        "passed": mean_pf <= max_allowed_pf,
    }


# ---------------------------------------------------------------------------
# 3. DEFLATED SHARPE RATIO (BAILEY & LOPEZ DE PRADO, 2014)
# ---------------------------------------------------------------------------
def deflated_sharpe_ratio(
    returns: Iterable[float],
    trial_sharpes: Optional[Iterable[float]] = None,
    n_effective_trials: Optional[float] = None,
    trial_sr_std: Optional[float] = None,
    confidence_threshold: float = 0.95,
) -> dict:
    """
    Computes Deflated Sharpe Ratio (DSR).
    CRITICAL: Both `returns` and `trial_sharpes` MUST be at the exact same
    UNANNUALIZED sampling frequency (e.g., daily returns & daily Sharpes).
    Uses Pearson kurtosis (Normal = 3.0), NOT Fisher excess kurtosis.
    """
    r = np.asarray(list(returns), dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 3:
        raise ValueError("Need at least 3 return observations for DSR.")

    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return {"dsr": 0.0, "sr": 0.0, "sr_hurdle": 0.0, "passed": False}

    sr = float(np.mean(r) / std)  # strictly unannualized

    # Sample skewness and Pearson kurtosis (Normal = 3.0)
    z = (r - np.mean(r)) / np.std(r, ddof=0)
    skew = float(np.mean(z**3))
    kurt_pearson = float(np.mean(z**4))

    # Determine effective number of trials and cross-sectional std of trial SRs
    if trial_sharpes is not None:
        ts = np.asarray(list(trial_sharpes), dtype=float)
        ts = ts[np.isfinite(ts)]
        n_eff = float(n_effective_trials if n_effective_trials is not None else len(ts))
        sr_std = float(np.std(ts, ddof=1)) if len(ts) >= 2 else 0.0
    else:
        n_eff = float(n_effective_trials or 1.0)
        sr_std = float(trial_sr_std or 0.0)

    # Expected maximum SR under null (Extreme Value approximation)
    if n_eff > 1.0 and sr_std > 0.0:
        z1 = _NORM.inv_cdf(1.0 - 1.0 / n_eff)
        z2 = _NORM.inv_cdf(1.0 - 1.0 / (n_eff * math.e))
        sr_hurdle = sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)
    else:
        sr_hurdle = 0.0

    # Non-normal Sharpe variance adjustment
    var_term = 1.0 - skew * sr + ((kurt_pearson - 1.0) / 4.0) * (sr**2)
    var_term = max(var_term, 1e-12)

    z_score = (sr - sr_hurdle) * math.sqrt(t - 1) / math.sqrt(var_term)
    dsr = float(_NORM.cdf(z_score))

    return {
        "dsr": dsr,
        "sr_unannualized": sr,
        "sr_hurdle": float(sr_hurdle),
        "skew": skew,
        "kurtosis_pearson": kurt_pearson,
        "passed": dsr >= confidence_threshold,
    }


# ---------------------------------------------------------------------------
# 4. THE FOUR KILL SWITCHES & AUDIT REPORT
# ---------------------------------------------------------------------------
def _profit_factor(r_multiples: np.ndarray) -> float:
    wins = float(r_multiples[r_multiples > 0].sum())
    losses = float(-r_multiples[r_multiples < 0].sum())
    if losses <= 1e-12:
        return float("inf") if wins > 0 else 0.0
    return wins / losses


def _max_drawdown_r(r_multiples: np.ndarray) -> float:
    eq = np.cumsum(r_multiples)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = eq - peak
    return float(np.min(dd)) if len(dd) else 0.0


def audit_strategy(
    trade_r: Iterable[float],
    period_returns: Iterable[float],
    trial_sharpes: Optional[Iterable[float]] = None,
    n_effective_trials: Optional[float] = None,
    periods_per_year: int = 252,
    remove_top_k: int = 3,
    trade_r_2x_cost: Optional[Iterable[float]] = None,
    trade_r_1bar_delay: Optional[Iterable[float]] = None,
    neighbor_pfs: Optional[Iterable[float]] = None,
    canary_result: Optional[dict] = None,
    print_report: bool = True,
) -> dict:
    """
    Runs all validation gates and prints a PASS/FAIL kill-switch table.
    """
    r_arr = np.asarray(list(trade_r), dtype=float)
    r_arr = r_arr[np.isfinite(r_arr)]
    ret_arr = np.asarray(list(period_returns), dtype=float)
    ret_arr = ret_arr[np.isfinite(ret_arr)]

    # Gate 1: R-Multiple & Vol-Normalized Metrics
    base_pf = _profit_factor(r_arr)
    exp_r = float(np.mean(r_arr)) if len(r_arr) else 0.0
    max_dd_r = _max_drawdown_r(r_arr)
    ann_sharpe = (
        float((np.mean(ret_arr) / np.std(ret_arr, ddof=1)) * math.sqrt(periods_per_year))
        if len(ret_arr) > 2 and np.std(ret_arr, ddof=1) > 1e-12
        else 0.0
    )
    g1_pass = (len(r_arr) >= 30) and (base_pf > 1.15) and (exp_r > 0.0)

    # Gate 2: Top-K Outlier Removal
    if len(r_arr) > remove_top_k:
        trimmed = np.sort(r_arr)[:-remove_top_k]
        trim_pf = _profit_factor(trimmed)
        trim_net_r = float(np.sum(trimmed))
    else:
        trim_pf, trim_net_r = 0.0, -999.0
    g2_pass = (trim_pf > 1.0) and (trim_net_r > 0.0)

    # Gate 3A: 2x Friction Stress
    g3a_pf, g3a_pass = None, None
    if trade_r_2x_cost is not None:
        arr_2x = np.asarray(list(trade_r_2x_cost), dtype=float)
        g3a_pf = _profit_factor(arr_2x)
        g3a_pass = g3a_pf > 1.0

    # Gate 3B: 1-Bar Entry Delay Stress
    g3b_pf, g3b_pass = None, None
    if trade_r_1bar_delay is not None:
        arr_del = np.asarray(list(trade_r_1bar_delay), dtype=float)
        g3b_pf = _profit_factor(arr_del)
        g3b_pass = g3b_pf > 1.0

    # Gate 4: Neighbor Stability Plateau (>= 70% profitable)
    g4_pct, g4_pass = None, None
    if neighbor_pfs is not None:
        npfs = np.asarray(list(neighbor_pfs), dtype=float)
        g4_pct = float(np.mean(npfs > 1.0) * 100.0) if len(npfs) else 0.0
        g4_pass = g4_pct >= 70.0

    # Gate 5: Deflated Sharpe Ratio (>= 0.95)
    dsr_res = deflated_sharpe_ratio(
        returns=ret_arr,
        trial_sharpes=trial_sharpes,
        n_effective_trials=n_effective_trials,
    )

    checks = [
        ("1. R-Metrics & Sharpe", f"N={len(r_arr)}, PF={base_pf:.2f}, Exp={exp_r:+.2f}R, DD={max_dd_r:.1f}R, AnnSR={ann_sharpe:.2f}", g1_pass),
        (f"2. Drop Top {remove_top_k} Winners", f"PF={trim_pf:.2f}, Net={trim_net_r:+.1f}R", g2_pass),
        ("3a. 2x Friction Stress", f"PF={g3a_pf:.2f}" if g3a_pf is not None else "SKIPPED", g3a_pass),
        ("3b. 1-Bar Delay Stress", f"PF={g3b_pf:.2f}" if g3b_pf is not None else "SKIPPED", g3b_pass),
        ("4. Neighbor Plateau", f"{g4_pct:.1f}% profitable (req >=70%)" if g4_pct is not None else "SKIPPED", g4_pass),
        ("5. Deflated Sharpe (DSR)", f"DSR={dsr_res['dsr']:.3f} (req >=0.95, hurdle={dsr_res['sr_hurdle']:.4f})", dsr_res["passed"]),
        (
            "6. Noise Canary",
            f"Mean Noise PF={canary_result['mean_noise_pf']:.2f} (req <=1.05)" if canary_result else "SKIPPED",
            canary_result["passed"] if canary_result else None,
        ),
    ]

    executed_passes = [c[2] for c in checks if c[2] is not None]
    overall_pass = all(executed_passes) and len(executed_passes) >= 3

    if print_report:
        print("\n" + "=" * 78)
        print("BACKTEST VALIDATION AUDIT")
        print("=" * 78)
        for name, detail, status in checks:
            tag = "PASS" if status is True else ("FAIL" if status is False else "----")
            print(f"[{tag}] {name:<25} | {detail}")
        print("-" * 78)
        print(f"FINAL VERDICT: {'PROMOTE TO PAPER/OOS' if overall_pass else 'REJECT / DO NOT DEPLOY'}")
        print("=" * 78 + "\n")

    return {"overall_pass": overall_pass, "checks": checks, "dsr": dsr_res}
