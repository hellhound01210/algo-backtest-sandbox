from dataclasses import dataclass


@dataclass(frozen=True)
class MISCostConfig:
    brokerage_pct: float = 0.0003
    brokerage_cap_inr: float = 20.0
    stt_sell_pct: float = 0.00025
    nse_txn_pct: float = 0.0000322
    sebi_pct: float = 0.000001
    stamp_buy_pct: float = 0.00003
    gst_pct: float = 0.18
    slippage_base_bps_per_side: float = 3.5
    slippage_stress_bps_per_side: float = 8.5


def round_trip_cost_inr(
    buy_value: float,
    sell_value: float,
    cfg: MISCostConfig,
    stress: bool = False,
) -> float:
    """Exact NSE cash MIS brokerage + statutory taxes + slippage in INR."""
    brok_buy = min(cfg.brokerage_cap_inr, buy_value * cfg.brokerage_pct)
    brok_sell = min(cfg.brokerage_cap_inr, sell_value * cfg.brokerage_pct)
    brokerage = brok_buy + brok_sell

    turnover = buy_value + sell_value
    stt = sell_value * cfg.stt_sell_pct
    exchange = turnover * cfg.nse_txn_pct
    sebi = turnover * cfg.sebi_pct
    stamp = buy_value * cfg.stamp_buy_pct
    gst = cfg.gst_pct * (brokerage + exchange + sebi)

    slip_bps = (
        cfg.slippage_stress_bps_per_side
        if stress
        else cfg.slippage_base_bps_per_side
    )
    slippage = turnover * (slip_bps / 10_000.0)

    return brokerage + stt + exchange + sebi + stamp + gst + slippage
