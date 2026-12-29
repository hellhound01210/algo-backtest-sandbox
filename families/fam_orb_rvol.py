from itertools import product
import polars as pl

PARAM_GRID = [
    {"orb_mins": o, "rvol_min": r, "sl_atr": s, "rr_mult": 2.5}
    for o, r, s in product([15, 30, 45], [1.5, 2.0, 2.5, 3.0], [0.25, 0.35, 0.50])
]


def _orb_cutoff_tod(orb_mins: int) -> str:
    total = 9 * 60 + 15 + orb_mins
    return f"{total // 60:02d}:{total % 60:02d}"


def generate_signals(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    cutoff = _orb_cutoff_tod(params["orb_mins"])
    rvol_min = params["rvol_min"]
    sl_atr = params["sl_atr"]
    rr_mult = params["rr_mult"]

    orb = (
        df.filter(pl.col("tod") < cutoff)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("high").max().alias("orb_high"),
            pl.col("low").min().alias("orb_low"),
        )
    )

    out = (
        df.join(orb, on=["symbol", "date"], how="left")
        .with_columns(
            pl.when(
                (pl.col("tod") >= cutoff)
                & (pl.col("close") > pl.col("orb_high"))
                & (pl.col("tod_rvol") >= rvol_min)
                & (pl.col("bench_ret") > 0)
            )
            .then(1)
            .when(
                (pl.col("tod") >= cutoff)
                & (pl.col("close") < pl.col("orb_low"))
                & (pl.col("tod_rvol") >= rvol_min)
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
