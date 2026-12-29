from itertools import product
import polars as pl

PARAM_GRID = [
    {"range_atr": r, "sl_atr": s, "rr_mult": m}
    for r, s, m in product([0.35, 0.50, 0.65], [0.20, 0.30, 0.40], [2.0, 2.5, 3.0])
]


def generate_signals(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    range_atr = params["range_atr"]
    sl_atr = params["sl_atr"]
    rr_mult = params["rr_mult"]

    # Measure 09:15-10:15 trend-day confirmation
    early = (
        df.filter(pl.col("tod") <= "10:15")
        .group_by(["symbol", "date"])
        .agg(
            (pl.col("high").max() - pl.col("low").min()).alias("early_range"),
            (pl.col("close") > pl.col("vwap")).mean().alias("pct_above_vwap"),
        )
    )

    out = (
        df.join(early, on=["symbol", "date"], how="left")
        .sort(["symbol", "date", "tod"])
        .with_columns(
            pl.col("low").shift(1).over(["symbol", "date"]).alias("prev_low"),
            pl.col("high").shift(1).over(["symbol", "date"]).alias("prev_high"),
            pl.col("vwap").shift(1).over(["symbol", "date"]).alias("prev_vwap"),
        )
        .with_columns(
            pl.when(
                (pl.col("tod") > "10:15")
                & (pl.col("early_range") >= pl.col("atr14") * range_atr)
                & (pl.col("pct_above_vwap") >= 0.75)
                & (pl.col("prev_low") <= pl.col("prev_vwap") + 0.10 * pl.col("atr14"))
                & (pl.col("close") > pl.col("prev_high"))
                & (pl.col("bench_ret") > 0)
            )
            .then(1)
            .when(
                (pl.col("tod") > "10:15")
                & (pl.col("early_range") >= pl.col("atr14") * range_atr)
                & (pl.col("pct_above_vwap") <= 0.25)
                & (pl.col("prev_high") >= pl.col("prev_vwap") - 0.10 * pl.col("atr14"))
                & (pl.col("close") < pl.col("prev_low"))
                & (pl.col("bench_ret") < 0)
            )
            .then(-1)
            .otherwise(0)
            .alias("signal"),
            (pl.col("atr14") * sl_atr).alias("sl_dist"),
            (pl.col("atr14") * sl_atr * rr_mult).alias("tp_dist"),
        )
    )
    return out
