import polars as pl


def build_causal_features(
    df: pl.DataFrame,
    benchmark_symbol: str = "NIFTYBEES",
    min_bars_per_day: int = 70,
    min_turnover_inr: float = 250_000_000.0,
) -> pl.DataFrame:
    """
    Expects tidy 5m OHLCV DataFrame with columns:
    [symbol, timestamp (IST datetime), open, high, low, close, volume]
    """
    df = (
        df.with_columns(
            pl.col("timestamp").dt.date().alias("date"),
            pl.col("timestamp").dt.strftime("%H:%M").alias("tod"),
        )
        .sort(["symbol", "timestamp"])
    )

    bar_counts = df.group_by(["symbol", "date"]).len().rename({"len": "n_bars"})
    df = df.join(bar_counts, on=["symbol", "date"], how="inner").filter(
        pl.col("n_bars") >= min_bars_per_day
    )

    daily = (
        df.group_by(["symbol", "date"])
        .agg(
            pl.col("high").max().alias("d_high"),
            pl.col("low").min().alias("d_low"),
            pl.col("close").last().alias("d_close"),
            pl.col("volume").sum().alias("d_vol"),
            (pl.col("close") * pl.col("volume")).sum().alias("d_turnover"),
        )
        .sort(["symbol", "date"])
        .with_columns(pl.col("d_close").shift(1).over("symbol").alias("prev_close"))
        .with_columns(
            pl.max_horizontal(
                pl.col("d_high") - pl.col("d_low"),
                (pl.col("d_high") - pl.col("prev_close")).abs(),
                (pl.col("d_low") - pl.col("prev_close")).abs(),
            ).alias("tr"),
            (
                (pl.col("d_high") - pl.col("prev_close")).abs()
                / pl.col("prev_close")
            ).alias("overnight_jump"),
        )
        .with_columns(
            pl.col("tr")
            .rolling_mean(window_size=14)
            .shift(1)
            .over("symbol")
            .alias("atr14"),
            pl.col("d_turnover")
            .rolling_median(window_size=20)
            .shift(1)
            .over("symbol")
            .alias("med_20d_turnover"),
            (pl.col("overnight_jump") <= 0.25).alias("corp_action_ok"),
        )
        .select(
            ["symbol", "date", "atr14", "med_20d_turnover", "corp_action_ok"]
        )
    )

    df = df.with_columns(
        pl.col("volume").cum_sum().over(["symbol", "date"]).alias("cum_vol"),
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume"))
        .cum_sum()
        .over(["symbol", "date"])
        .alias("cum_pv"),
    ).with_columns(
        (pl.col("cum_pv") / pl.col("cum_vol").replace(0, None)).alias("vwap")
    )

    tod_base = (
        df.select(["symbol", "date", "tod", "cum_vol"])
        .sort(["symbol", "tod", "date"])
        .with_columns(
            pl.col("cum_vol")
            .rolling_median(window_size=20)
            .shift(1)
            .over(["symbol", "tod"])
            .alias("tod_vol_med20")
        )
        .select(["symbol", "date", "tod", "tod_vol_med20"])
    )

    bench = (
        df.filter(pl.col("symbol") == benchmark_symbol)
        .select(["date", "tod", "close"])
        .rename({"close": "b_close"})
    )
    bench_anchor = (
        bench.filter(pl.col("tod") == "09:20")
        .select(["date", "b_close"])
        .rename({"b_close": "b_anchor"})
    )
    bench = (
        bench.join(bench_anchor, on="date", how="left")
        .with_columns(
            ((pl.col("b_close") - pl.col("b_anchor")) / pl.col("b_anchor")).alias(
                "bench_ret"
            )
        )
        .select(["date", "tod", "bench_ret"])
    )

    out = (
        df.join(daily, on=["symbol", "date"], how="left")
        .join(tod_base, on=["symbol", "date", "tod"], how="left")
        .join(bench, on=["date", "tod"], how="left")
        .with_columns(
            (pl.col("cum_vol") / pl.col("tod_vol_med20").replace(0, None)).alias(
                "tod_rvol"
            ),
            (
                (pl.col("med_20d_turnover") >= min_turnover_inr)
                & pl.col("corp_action_ok").fill_null(False)
                & pl.col("atr14").is_not_null()
            ).alias("eligible"),
        )
        .filter(pl.col("symbol") != benchmark_symbol)
        .sort(["date", "tod", "symbol"])
    )
    return out
