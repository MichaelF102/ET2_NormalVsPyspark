"""Data Pipeline — Ingestion, Cleaning (Silver), Feature Engineering (Gold), Subsets, and Synthetic Generation.

Combines the Medallion architecture (Bronze -> Silver -> Gold) and data utilities into a unified pipeline module.
"""
from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from src.utils import load_config, result_path, timed

# --------------------------------------------------------------------------- #
# Constants & Schemas
# --------------------------------------------------------------------------- #
REQUIRED_NUMERIC = [
    "passenger_count",
    "trip_distance",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
]

FEATURE_COLS = [
    "vendor_id_num",
    "passenger_count",
    "trip_distance",
    "pickup_hour",
    "pickup_dow",
    "pickup_month",
    "is_weekend",
    "store_and_fwd_num",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "haversine_distance",
]

TARGET_COL = "trip_duration_seconds"
EARTH_RADIUS_KM = 6371.0088

SPARK_SCHEMA = StructType(
    [
        StructField("vendor_id", StringType(), True),
        StructField("pickup_datetime", TimestampType(), True),
        StructField("dropoff_datetime", TimestampType(), True),
        StructField("passenger_count", DoubleType(), True),
        StructField("trip_distance", DoubleType(), True),
        StructField("pickup_longitude", DoubleType(), True),
        StructField("pickup_latitude", DoubleType(), True),
        StructField("rate_code", StringType(), True),
        StructField("store_and_fwd_flag", StringType(), True),
        StructField("dropoff_longitude", DoubleType(), True),
        StructField("dropoff_latitude", DoubleType(), True),
        StructField("payment_type", StringType(), True),
        StructField("fare_amount", DoubleType(), True),
        StructField("surcharge", DoubleType(), True),
        StructField("mta_tax", DoubleType(), True),
        StructField("tip_amount", DoubleType(), True),
        StructField("tolls_amount", DoubleType(), True),
        StructField("total_amount", DoubleType(), True),
    ]
)


def spark_schema() -> StructType:
    return SPARK_SCHEMA


# --------------------------------------------------------------------------- #
# 1. Bronze Layer (Ingestion)
# --------------------------------------------------------------------------- #
def ingest_pandas(cfg: dict[str, Any], nrows: int | None = None) -> pd.DataFrame:
    """Read raw CSV with pandas."""
    path = cfg["data"]["raw_csv"]
    df = pd.read_csv(path, nrows=nrows)
    col_map = cfg.get("data", {}).get("column_map", {})
    if col_map:
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    return df


def ingest_spark(
    spark: SparkSession, cfg: dict[str, Any], nrows: int | None = None
) -> DataFrame:
    """Read raw CSV with Spark using explicit schema."""
    path = cfg["data"]["raw_csv"]
    df = spark.read.format("csv").options(header=True).schema(SPARK_SCHEMA).load(path)
    if nrows is not None:
        df = df.limit(nrows)
    return df


def write_bronze(df: DataFrame, cfg: dict[str, Any]) -> str:
    """Persist Bronze Parquet table."""
    out = f"{cfg['paths']['bronze_dir']}/bronze.parquet"
    df.write.mode("overwrite").parquet(out)
    return out


def read_bronze(spark: SparkSession, cfg: dict[str, Any]) -> DataFrame:
    out = f"{cfg['paths']['bronze_dir']}/bronze.parquet"
    return spark.read.parquet(out)


# --------------------------------------------------------------------------- #
# 2. Silver Layer (Cleaning & Boundary Validation)
# --------------------------------------------------------------------------- #
def _duration_expr(cfg: dict[str, Any]) -> tuple[float, float]:
    c = cfg["cleaning"]
    return float(c["min_duration_sec"]), float(c["max_duration_sec"])


def clean_pandas(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Clean data using pandas: filter invalid trips, encode flags, assign row_id."""
    c = cfg["cleaning"]
    min_dur, max_dur = _duration_expr(cfg)

    df = df.copy()
    col_map = cfg.get("data", {}).get("column_map", {})
    if col_map:
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce", utc=False)
    df["dropoff_datetime"] = pd.to_datetime(df["dropoff_datetime"], errors="coerce", utc=False)

    df["trip_duration_seconds"] = (
        df["dropoff_datetime"] - df["pickup_datetime"]
    ).dt.total_seconds()

    required = REQUIRED_NUMERIC + ["pickup_datetime", "dropoff_datetime"]
    df = df.dropna(subset=required)

    df = df[df["trip_duration_seconds"].between(min_dur, max_dur)]
    df = df[df["trip_distance"].between(c["min_trip_distance"], c["max_trip_distance"])]
    speed_mph = df["trip_distance"] / (df["trip_duration_seconds"] / 3600.0)
    df = df[speed_mph <= c["max_speed_mph"]]
    lon = c["bbox"]["lon"]
    lat = c["bbox"]["lat"]
    df = df[
        df["pickup_longitude"].between(lon[0], lon[1])
        & df["pickup_latitude"].between(lat[0], lat[1])
        & df["dropoff_longitude"].between(lon[0], lon[1])
        & df["dropoff_latitude"].between(lat[0], lat[1])
    ]

    df["vendor_id_num"] = (df["vendor_id"].astype(str) != "1").astype(int)
    df["store_and_fwd_num"] = (
        df["store_and_fwd_flag"].astype(str).str.strip().str.upper() == "Y"
    ).astype(int)

    for col in REQUIRED_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_NUMERIC)

    df = df.reset_index(drop=True)
    df["row_id"] = df.index.astype("int64")
    return df


def clean_spark(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    """Spark twin of clean_pandas — identical cleaning rules and output."""
    c = cfg["cleaning"]
    min_dur, max_dur = _duration_expr(cfg)

    out = df.withColumn(
        "trip_duration_seconds",
        F.unix_timestamp("dropoff_datetime") - F.unix_timestamp("pickup_datetime"),
    )
    out = out.withColumn("trip_duration_seconds", out["trip_duration_seconds"].cast(DoubleType()))

    out = out.filter(F.col("pickup_datetime").isNotNull() & F.col("dropoff_datetime").isNotNull())
    for col in REQUIRED_NUMERIC:
        out = out.filter(F.col(col).isNotNull())

    out = out.filter(
        F.col("trip_duration_seconds").between(min_dur, max_dur)
        & F.col("trip_distance").between(c["min_trip_distance"], c["max_trip_distance"])
    )
    speed_mph = F.col("trip_distance") / (F.col("trip_duration_seconds") / 3600.0)
    out = out.filter(speed_mph <= c["max_speed_mph"])
    lon = c["bbox"]["lon"]
    lat = c["bbox"]["lat"]
    out = out.filter(
        F.col("pickup_longitude").between(lon[0], lon[1])
        & F.col("pickup_latitude").between(lat[0], lat[1])
        & F.col("dropoff_longitude").between(lon[0], lon[1])
        & F.col("dropoff_latitude").between(lat[0], lat[1])
    )

    out = out.withColumn(
        "vendor_id_num",
        F.when(F.col("vendor_id").cast("string") != "1", 1).otherwise(0),
    )
    out = out.withColumn(
        "store_and_fwd_num",
        F.when(F.upper(F.trim(F.col("store_and_fwd_flag"))) == "Y", 1).otherwise(0),
    )

    rdd = out.coalesce(1).rdd.zipWithIndex().map(lambda r: r[0].asDict() | {"row_id": int(r[1])})
    out = rdd.toDF()
    return out.select(
        ["vendor_id_num", "store_and_fwd_num", "row_id"]
        + REQUIRED_NUMERIC
        + ["pickup_datetime", "dropoff_datetime", "trip_duration_seconds"]
    )


def spark_session_from_cfg(cfg: dict[str, Any]) -> SparkSession:
    """Build local SparkSession from configuration."""
    spark_cfg = cfg["spark"]
    builder = SparkSession.builder.appName("ml-at-scale").master(spark_cfg["master"])
    builder.config("spark.driver.memory", spark_cfg["driver_memory"])
    builder.config("spark.executor.memory", spark_cfg["executor_memory"])
    builder.config("spark.ui.enabled", spark_cfg["ui_enabled"])
    for k, v in spark_cfg.get("extra_confs", {}).items():
        builder.config(k, v)
    return builder.getOrCreate()


# --------------------------------------------------------------------------- #
# 3. Gold Layer (Feature Engineering)
# --------------------------------------------------------------------------- #
def haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray | float:
    """Great-circle distance in km between two lon/lat points."""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _dt_features(dt: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pickup_hour": dt.dt.hour,
            "pickup_dow": dt.dt.dayofweek,
            "pickup_month": dt.dt.month,
            "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
        }
    )


def fe_pandas(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Derive datetime + geography features in Pandas."""
    df = df.copy()
    dts = _dt_features(df["pickup_datetime"])
    df = pd.concat([df, dts], axis=1)

    df["haversine_distance"] = haversine_km(
        df["pickup_longitude"].to_numpy(),
        df["pickup_latitude"].to_numpy(),
        df["dropoff_longitude"].to_numpy(),
        df["dropoff_latitude"].to_numpy(),
    )

    out = df[["row_id", TARGET_COL] + FEATURE_COLS].copy()
    out["pickup_hour"] = out["pickup_hour"].astype("int32")
    out["pickup_dow"] = out["pickup_dow"].astype("int32")
    out["pickup_month"] = out["pickup_month"].astype("int32")
    out["is_weekend"] = out["is_weekend"].astype("int32")
    return out


def haversine_udf(lon1, lat1, lon2, lat2):
    """Spark column expression for great-circle distance (km)."""
    r = F.lit(EARTH_RADIUS_KM)
    dlon = F.radians(lon2) - F.radians(lon1)
    dlat = F.radians(lat2) - F.radians(lat1)
    a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.pow(F.sin(dlon / 2), 2)
    )
    return F.lit(2) * r * F.asin(F.sqrt(a))


def fe_spark(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    """Spark twin of fe_pandas — identical output schema."""
    df = df.withColumn("pickup_hour", F.hour("pickup_datetime"))
    df = df.withColumn("pickup_dow", F.dayofweek("pickup_datetime") - 1)
    df = df.withColumn("pickup_month", F.month("pickup_datetime"))
    df = df.withColumn(
        "is_weekend",
        F.when(F.dayofweek("pickup_datetime").isin(1, 7), 1).otherwise(0),
    )
    df = df.withColumn(
        "haversine_distance",
        haversine_udf(
            F.col("pickup_longitude"),
            F.col("pickup_latitude"),
            F.col("dropoff_longitude"),
            F.col("dropoff_latitude"),
        ),
    )
    return df.select(["row_id", TARGET_COL] + FEATURE_COLS)


# --------------------------------------------------------------------------- #
# 4. Medallion Pipeline Execution
# --------------------------------------------------------------------------- #
def run_de_pipeline(cfg: dict[str, Any], partition: bool = True) -> None:
    """Run full Medallion Data Engineering pipeline (CSV -> Bronze -> Silver -> Gold)."""
    spark = spark_session_from_cfg(cfg)
    stages: list[dict[str, Any]] = []

    with timed("bronze (csv -> parquet)") as t:
        raw = ingest_spark(spark, cfg, nrows=None)
        write_bronze(raw, cfg)
    stages.append({"stage": "bronze", "rows": raw.count(), "seconds": t["seconds"]})

    with timed("silver (clean)") as t:
        silver = clean_spark(raw, cfg)
        silver_path = f"{cfg['paths']['silver_dir']}/silver.parquet"
        silver.write.mode("overwrite").parquet(silver_path)
    stages.append({"stage": "silver", "rows": silver.count(), "seconds": t["seconds"]})

    with timed("gold (features)") as t:
        gold = fe_spark(silver, cfg)
        gold_path = f"{cfg['paths']['gold_dir']}/gold.parquet"
        gold.write.mode("overwrite").parquet(gold_path)
        gold_rows = gold.count()

        if partition:
            part_path = f"{cfg['paths']['gold_dir']}/gold_partitioned"
            gold.write.mode("overwrite").partitionBy("pickup_month").parquet(part_path)
    stages.append({"stage": "gold", "rows": gold_rows, "seconds": t["seconds"]})

    spark.stop()

    for s in stages:
        print(f"[de_pipeline] {s['stage']:<20} {s['rows']:>10,} rows  {s['seconds']:.2f}s")

    out = result_path(cfg["paths"]["results_dir"], "de_pipeline.csv")
    pd.DataFrame(stages).to_csv(out, index=False)
    print(f"[de_pipeline] timings -> {out}")
    print(f"[de_pipeline] gold -> {gold_path}")
    if partition:
        print(f"[de_pipeline] gold (partitioned by pickup_month) -> {part_path}")


# --------------------------------------------------------------------------- #
# 5. Experiment Subsets Builder
# --------------------------------------------------------------------------- #
def build_one_subset(cfg: dict[str, Any], label: str, nrows: int | None) -> dict[str, str]:
    sub_dir = cfg["paths"]["subsets_dir"]
    os.makedirs(sub_dir, exist_ok=True)

    raw_path = os.path.join(sub_dir, f"raw_subset_{label}.csv")
    gold_path = os.path.join(sub_dir, f"gold_subset_{label}.parquet")

    with timed(f"build {label}") as t:
        raw = pd.read_csv(cfg["data"]["raw_csv"], nrows=nrows)
        raw.to_csv(raw_path, index=False)
        cleaned = clean_pandas(raw, cfg)
        gold = fe_pandas(cleaned, cfg)
        gold.to_parquet(gold_path, index=False)

    print(f"[subsets] {label}: {t['seconds']:.2f}s -> {gold_path} ({len(gold)} rows)")
    return {"label": label, "raw": raw_path, "gold": gold_path}


def build_all_subsets(
    cfg: dict[str, Any], labels: list[str] | None = None
) -> dict[str, dict[str, str]]:
    sizes = cfg["experiment"]["sizes"]
    if labels:
        sizes = {k: v for k, v in sizes.items() if k in labels}
    built: dict[str, dict[str, str]] = {}
    for label, n in sizes.items():
        nrows = None if n == 0 else int(n)
        built[label] = build_one_subset(cfg, label, nrows)
    return built


# --------------------------------------------------------------------------- #
# 6. Synthetic Data Generator
# --------------------------------------------------------------------------- #
NYC_LON = (-74.35, -73.70)
NYC_LAT = (40.49, 40.92)


def _synthetic_chunk(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2015-01-01").tz_localize(None)
    seconds_in_month = 31 * 86400
    pickup_epoch = start.value // 10**9 + rng.integers(0, seconds_in_month, rows)
    pickup = pd.to_datetime(pickup_epoch, unit="s")

    duration = rng.integers(60, 3600, rows)
    dropoff = pickup + pd.to_timedelta(duration, unit="s")

    trip_distance = rng.uniform(0.1, 30.0, rows)
    speed_mph = trip_distance / (duration / 3600.0)
    trip_distance = trip_distance[speed_mph <= 120]

    p_lon = rng.uniform(*NYC_LON, rows)
    p_lat = rng.uniform(*NYC_LAT, rows)
    d_lon = p_lon + rng.normal(0, 0.02, rows)
    d_lat = p_lat + rng.normal(0, 0.02, rows)

    rows_now = len(trip_distance)

    def _cut(a):
        return a[:rows_now]

    passenger_count = rng.integers(1, 7, rows_now)
    vendor_id = rng.integers(1, 3, rows_now).astype(str)
    rate_code = rng.integers(1, 3, rows_now).astype(str)
    store_and_fwd = rng.choice(["N", "Y"], rows_now, p=[0.99, 0.01])
    payment_type = rng.integers(1, 5, rows_now).astype(str)
    fare_amount = np.round(trip_distance * 2.5 + 2.5 + rng.normal(0, 1, rows_now), 2)
    surcharge = np.where(duration > 1800, 0.5, 0.0)
    mta_tax = np.full(rows_now, 0.5)
    tip_amount = np.round(
        np.where(payment_type == "1", fare_amount * rng.uniform(0.1, 0.3, rows_now), 0), 2
    )
    tolls_amount = np.round(
        np.where(rng.random(rows_now) < 0.03, rng.uniform(1, 10, rows_now), 0), 2
    )
    total_amount = np.round(fare_amount + surcharge + mta_tax + tip_amount + tolls_amount, 2)

    return pd.DataFrame(
        {
            "vendor_id": _cut(vendor_id),
            "pickup_datetime": _cut(pickup),
            "dropoff_datetime": _cut(dropoff),
            "passenger_count": _cut(passenger_count),
            "trip_distance": _cut(np.round(trip_distance, 2)),
            "pickup_longitude": _cut(np.round(p_lon, 6)),
            "pickup_latitude": _cut(np.round(p_lat, 6)),
            "rate_code": _cut(rate_code),
            "store_and_fwd_flag": _cut(store_and_fwd),
            "dropoff_longitude": _cut(np.round(d_lon, 6)),
            "dropoff_latitude": _cut(np.round(d_lat, 6)),
            "payment_type": _cut(payment_type),
            "fare_amount": _cut(fare_amount),
            "surcharge": _cut(surcharge),
            "mta_tax": _cut(mta_tax),
            "tip_amount": _cut(tip_amount),
            "tolls_amount": _cut(tolls_amount),
            "total_amount": _cut(total_amount),
        }
    )


def generate_synthetic(path: str, rows: int, seed: int = 42, chunk: int = 500_000) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    written = 0
    c = 0
    while written < rows:
        n = min(chunk, rows - written)
        df = _synthetic_chunk(n, seed + c)
        header = written == 0
        df.to_csv(path, mode="a", index=False, header=header)
        written += len(df)
        c += 1
        print(f"[generate_synthetic] {written:,}/{rows:,}")
    print(f"[generate_synthetic] done -> {path}")


# --------------------------------------------------------------------------- #
# CLI Entrypoint
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Data Pipeline runner")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--build-subsets", action="store_true", help="build experiment subsets")
    ap.add_argument("--labels", nargs="*", default=None, help="subset labels e.g. 100k 500k 1m full")
    ap.add_argument("--generate-synthetic", action="store_true", help="generate synthetic CSV")
    ap.add_argument("--synth-out", default="data/raw/yellow_synthetic_10m.csv")
    ap.add_argument("--synth-rows", type=int, default=10_000_000)
    ap.add_argument("--no-partition", action="store_true", help="skip partitioned gold table")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.generate_synthetic:
        generate_synthetic(args.synth_out, args.synth_rows)
    elif args.build_subsets:
        build_all_subsets(cfg, args.labels)
    else:
        run_de_pipeline(cfg, partition=not args.no_partition)


if __name__ == "__main__":
    main()
