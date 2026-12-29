import io
import os
from pathlib import Path
import tarfile
import polars as pl
import requests

CACHE_DIR = Path(".cache_data")


def _download_release_asset(
    repo: str,
    tag: str,
    asset_name: str,
    dest_path: Path,
    token: str | None = None,
) -> Path:
    if dest_path.exists():
        return dest_path

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    meta_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    resp = requests.get(meta_url, headers=headers, timeout=60)
    resp.raise_for_status()
    assets = resp.json().get("assets", [])

    match = next((a for a in assets if a.get("name") == asset_name), None)
    if not match:
        raise FileNotFoundError(
            f"Asset '{asset_name}' not found in {repo} release '{tag}'"
        )

    dl_headers = {"Accept": "application/octet-stream"}
    if token:
        dl_headers["Authorization"] = f"Bearer {token}"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(match["url"], headers=dl_headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest_path


def _normalize_schema(df: pl.DataFrame, symbol_fallback: str) -> pl.DataFrame:
    lower_map = {c: c.lower() for c in df.columns}
    df = df.rename(lower_map)

    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit(symbol_fallback).alias("symbol"))

    ts_col = next(
        (c for c in ("timestamp", "datetime", "date", "time") if c in df.columns),
        None,
    )
    if ts_col is None:
        raise ValueError(f"No timestamp column found in columns: {df.columns}")
    if ts_col != "timestamp":
        df = df.rename({ts_col: "timestamp"})

    ts_dtype = df.schema["timestamp"]
    if ts_dtype == pl.String:
        df = df.with_columns(pl.col("timestamp").str.to_datetime(strict=False))

    return df.select(
        [
            pl.col("symbol").cast(pl.String),
            pl.col("timestamp"),
            pl.col("open").cast(pl.Float32),
            pl.col("high").cast(pl.Float32),
            pl.col("low").cast(pl.Float32),
            pl.col("close").cast(pl.Float32),
            pl.col("volume").cast(pl.Float32),
        ]
    ).drop_nulls(subset=["timestamp", "open", "high", "low", "close"])


def load_parquet_bundle(
    repo: str,
    tag: str,
    asset_name: str,
) -> pl.DataFrame:
    """Downloads a tar.gz Parquet bundle from GitHub Releases and returns a tidy Polars DataFrame."""
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    tar_path = _download_release_asset(
        repo=repo,
        tag=tag,
        asset_name=asset_name,
        dest_path=CACHE_DIR / asset_name,
        token=token,
    )

    frames: list[pl.DataFrame] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".parquet"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            sym = Path(member.name).stem.upper()
            part = pl.read_parquet(io.BytesIO(fobj.read()))
            frames.append(_normalize_schema(part, symbol_fallback=sym))

    if not frames:
        raise RuntimeError(f"No .parquet files found inside {tar_path}")

    return pl.concat(frames, how="vertical").sort(["symbol", "timestamp"])
