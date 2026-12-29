from itertools import product
import polars as pl

PARAM_GRID = [
    {"win_mins": w, "comp_ratio": c, "rr_mult": m}
    for w, c, m in product([30, 45, 60], [0.45, 0.55, 0.65], [2.0, 2.5, 3.5])
]


def _cutoff_tod(win_mins: int) -> str:
    total = 9 * 60 + 15 + win_mins
    return f"{total // 60:02d}:{total % 60:02d}"


def generate_signals(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    cutoff = _cutoff_tod(params["win_mins"])
    comp_ratio = params["comp_ratio"]
    rr_mult = params["rr_mult"]

    # Strictly causal 20-day median morning range per symbol
    win = (
        df.filter(pl.col("tod") < cutoff)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("high").max().alias("w_high"),
            pl.col("low").min().alias("w_low"),
        )
        .with_columns((pl.col("w_high") - pl.col("w_low")).alias("w_range"))
        .sort(["symbol", "date"])
        .with_columns(
            pl.col("w_range")
            .rolling_median(window_size=20)
            .shift(1)
            .over("symbol")
            .alias("w_range_med20")
        )
    )

    out = (
        df.join(win, on=["symbol", "date"], how="left")
        .with_columns(
            pl.min_horizontal(pl.col("w_range"), pl.col("atr14") * 0.40).alias(
                "sl_dist"
            ),
            (
                (pl.col("w_range") / pl.col("w_range_med20").replace(0, None))
                <= comp_ratio
            ).alias("is_compressed"),
        )
        .with_columns(
            pl.when(
                (pl.col("tod") >= cutoff)
                & pl.col("is_compressed").fill_null(False)
                & (pl.col("close") > pl.col("w_high"))
                & (pl.col("tod_rvol") >= 1.3)
            )
            .then(1)
            .when(
                (pl.col("tod") >= cutoff)
                & pl.col("is_compressed").fill_null(False)
                & (pl.col("close") < pl.col("w_low"))
                & (pl.col("tod_rvol") >= 1.3)
            )
            .then(-1)
            .otherwise(0)
            .alias("signal"),
            (pl.col("sl_dist") * rr_mult).alias("tp_dist"),
        )
    )
    return out
