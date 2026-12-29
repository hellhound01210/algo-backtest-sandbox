from itertools import product
import polars as pl

PARAM_GRID = [
    {"entry_time": t, "top_k": k, "sl_atr": s, "rr_mult": 3.0}
    for t, k, s in product(["09:45", "10:00", "10:15"], [2, 3, 5], [0.30, 0.45, 0.60])
]


def generate_signals(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    entry_time = params["entry_time"]
    top_k = params["top_k"]
    sl_atr = params["sl_atr"]
    rr_mult = params["rr_mult"]

    # Anchor each stock at 09:20 close (same anchor as NIFTYBEES benchmark)
    anchors = (
        df.filter(pl.col("tod") == "09:20")
        .select(["symbol", "date", "close"])
        .rename({"close": "s_anchor"})
    )

    snap = (
        df.filter((pl.col("tod") == entry_time) & pl.col("eligible"))
        .join(anchors, on=["symbol", "date"], how="left")
        .with_columns(
            ((pl.col("close") - pl.col("s_anchor")) / pl.col("s_anchor")).alias(
                "stock_ret"
            )
        )
        .with_columns(
            ((pl.col("stock_ret") - pl.col("bench_ret")) / (pl.col("atr14") / pl.col("s_anchor")))
            .alias("rs_score")
        )
        .filter(pl.col("tod_rvol") >= 1.5)
        .with_columns(
            pl.col("rs_score").rank(descending=True).over("date").alias("rank_long"),
            pl.col("rs_score").rank(descending=False).over("date").alias("rank_short"),
        )
        .with_columns(
            pl.when(pl.col("rank_long") <= top_k)
            .then(1)
            .when(pl.col("rank_short") <= top_k)
            .then(-1)
            .otherwise(0)
            .alias("snap_sig")
        )
        .select(["symbol", "date", "tod", "snap_sig"])
    )

    return (
        df.join(snap, on=["symbol", "date", "tod"], how="left")
        .with_columns(
            pl.col("snap_sig").fill_null(0).alias("signal"),
            (pl.col("atr14") * sl_atr).alias("sl_dist"),
            (pl.col("atr14") * sl_atr * rr_mult).alias("tp_dist"),
        )
        .drop("snap_sig")
    )
