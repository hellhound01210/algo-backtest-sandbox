import math
import numpy as np
from scipy.stats import norm


def profit_factor(pnls: np.ndarray) -> float:
    wins = pnls[pnls > 0].sum()
    losses = -pnls[pnls < 0].sum()
    if losses == 0:
        return 99.0 if wins > 0 else 0.0
    return float(wins / losses)


def deflated_sharpe_ratio(daily_returns: np.ndarray, total_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability."""
    n = len(daily_returns)
    if n < 30 or total_trials < 1:
        return 0.0
    mu = float(np.mean(daily_returns))
    sd = float(np.std(daily_returns, ddof=1))
    if sd <= 1e-12:
        return 0.0

    sr = mu / sd
    z = (daily_returns - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    gamma_em = 0.5772156649
    if total_trials == 1:
        sr_star = 0.0
    else:
        a = norm.ppf(1.0 - 1.0 / total_trials)
        b = norm.ppf(1.0 - 1.0 / (total_trials * math.e))
        sr_star = ((1.0 - gamma_em) * a + gamma_em * b) / math.sqrt(n - 1)

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2)
    if denom_sq <= 1e-12:
        return 0.0
    stat = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return float(norm.cdf(stat))


def evaluate_gates(
    trades_base: np.ndarray,
    trades_stress: np.ndarray,
    fold_pfs: list[float],
    daily_returns: np.ndarray,
    total_trials: int,
    trading_days: int,
    neighbor_pass_ratio: float,
    gates: dict,
) -> dict:
    years = max(trading_days / 252.0, 1e-6)
    trades_per_year = len(trades_base) / years
    trades_per_day = len(trades_base) / max(trading_days, 1)

    pf_base = profit_factor(trades_base)
    pf_stress = profit_factor(trades_stress)
    dsr = deflated_sharpe_ratio(daily_returns, total_trials)
    pos_folds = sum(1 for p in fold_pfs if p > gates["min_fold_pf"])

    checks = {
        "sample_band": (
            trades_per_year >= gates["min_trades_per_year"]
            and trades_per_day <= gates["max_trades_per_day"]
        ),
        "pf_base": pf_base >= gates["min_pf_base"],
        "pf_stress": pf_stress >= gates["min_pf_stress"],
        "fold_consistency": pos_folds >= gates["min_positive_cv_folds"],
        "dsr": dsr >= gates["min_dsr_prob"],
        "plateau": neighbor_pass_ratio >= gates["min_plateau_pass_ratio"],
    }

    return {
        "passed_discovery_gates": all(checks.values()),
        "checks": checks,
        "metrics": {
            "pf_base": round(pf_base, 3),
            "pf_stress": round(pf_stress, 3),
            "dsr": round(dsr, 4),
            "positive_folds": pos_folds,
            "trades_per_year": round(trades_per_year, 1),
            "trades_per_day": round(trades_per_day, 2),
            "neighbor_pass_ratio": round(neighbor_pass_ratio, 3),
        },
    }
