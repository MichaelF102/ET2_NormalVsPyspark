"""Machine Learning Pipelines — Scikit-Learn (Pandas) and Spark MLlib (PySpark).

Combines session setup, data preprocessing/vector assembly, model construction, and deterministic training runners for both frameworks.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd
from pyspark import SparkContext
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor as SparkRandomForestRegressor
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor

from src.data_pipeline import FEATURE_COLS, TARGET_COL
from src.utils import timed, track_peak_rss

# --------------------------------------------------------------------------- #
# 1. Spark Session & Memory Monitoring
# --------------------------------------------------------------------------- #
def build_spark_session(cfg: dict[str, Any]) -> SparkSession:
    """Configure and build a local SparkSession."""
    s = cfg["spark"]
    builder = (
        SparkSession.builder.appName("ml-at-scale")
        .master(s["master"])
        .config("spark.driver.memory", s["driver_memory"])
        .config("spark.executor.memory", s["executor_memory"])
        .config("spark.ui.enabled", s["ui_enabled"])
    )
    for k, v in s.get("extra_confs", {}).items():
        builder.config(k, v)
    return builder.getOrCreate()


class ExecutorMemoryProbe:
    """Samples Spark executor memory in the background to report peak MB used."""

    def __init__(self, sc: SparkContext, interval: float = 0.2) -> None:
        self.sc = sc
        self.interval = interval
        self.peak_used_mb = 0.0
        self.total_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            status = self.sc.getExecutorMemoryStatus()
        except Exception:
            return
        if not status:
            return
        total = sum(v[0] for v in status.values())
        used = sum(v[0] - v[1] for v in status.values())
        self.total_mb = max(self.total_mb, total / 1048576.0)
        self.peak_used_mb = max(self.peak_used_mb, used / 1048576.0)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval)
        self._thread = None


def num_partitions(df: DataFrame) -> int:
    return df.rdd.getNumPartitions()


# --------------------------------------------------------------------------- #
# 2. Pandas + Scikit-Learn Pipeline
# --------------------------------------------------------------------------- #
def load_gold_pandas(parquet_path: str) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


def split_by_row_id(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Engine-identical deterministic split: row_id % mod < threshold -> train."""
    method = cfg["experiment"]["split_method"]
    if method != "row_id_mod":
        raise ValueError(f"Unsupported split method: {method}")

    mod = int(cfg["experiment"]["split_mod"])
    thr = int(cfg["experiment"]["split_threshold"])
    train_mask = df["row_id"] % mod < thr
    return df[train_mask].copy(), df[~train_mask].copy()


def to_xy(df: pd.DataFrame, feature_cols: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    cols = feature_cols or FEATURE_COLS
    X = df[cols].to_numpy(dtype="float64")
    y = df[TARGET_COL].to_numpy(dtype="float64")
    return X, y


def make_dataset_sklearn(parquet_path: str, cfg: dict[str, Any]) -> tuple:
    gold = load_gold_pandas(parquet_path)
    train, test = split_by_row_id(gold, cfg)
    X_train, y_train = to_xy(train)
    X_test, y_test = to_xy(test)
    return X_train, y_train, X_test, y_test, len(train), len(test)


def make_model_sklearn(cfg: dict[str, Any]) -> SklearnRandomForestRegressor:
    p = cfg["model"]["sklearn"]
    return SklearnRandomForestRegressor(
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        max_features=p["max_features"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        n_jobs=p["n_jobs"],
        random_state=p["random_state"],
    )


def run_sklearn_pipeline(parquet_path: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """End-to-end Pandas/scikit-learn ML pipeline execution."""
    from src.benchmark import regression_metrics

    result: dict[str, Any] = {}

    with timed("pandas_load") as t:
        X_train, y_train, X_test, y_test, n_train, n_test = make_dataset_sklearn(parquet_path, cfg)
    result["load_time_s"] = t["seconds"]

    with timed("pandas_train") as t, track_peak_rss() as sampler:
        model = make_model_sklearn(cfg)
        model.fit(X_train, y_train)
    result["train_time_s"] = t["seconds"]
    result["train_peak_ram_mb"] = sampler.peak_mb

    with timed("pandas_infer") as t:
        y_pred = model.predict(X_test)
    result["infer_time_s"] = t["seconds"]
    result["n_train"] = n_train
    result["n_test"] = n_test

    result["metrics"] = regression_metrics(y_test, y_pred)
    result["predictions"] = y_pred
    result["y_test"] = y_test
    result["model"] = model
    return result


# Alias for backward compatibility
run_pandas_pipeline = run_sklearn_pipeline


# --------------------------------------------------------------------------- #
# 3. PySpark + Spark MLlib Pipeline
# --------------------------------------------------------------------------- #
def load_gold_spark(spark: SparkSession, parquet_path: str) -> DataFrame:
    return spark.read.parquet(parquet_path)


def split_by_row_id_spark(df: DataFrame, cfg: dict[str, Any]) -> tuple[DataFrame, DataFrame]:
    """Engine-identical deterministic split for Spark."""
    method = cfg["experiment"]["split_method"]
    if method != "row_id_mod":
        raise ValueError(f"Unsupported split method: {method}")

    mod = int(cfg["experiment"]["split_mod"])
    thr = int(cfg["experiment"]["split_threshold"])
    train = df.filter(F.col("row_id") % mod < thr)
    test = df.filter(F.col("row_id") % mod >= thr)
    return train, test


def with_feature_vector(df: DataFrame, feature_cols: list[str] | None = None) -> DataFrame:
    cols = feature_cols or FEATURE_COLS
    assembler = VectorAssembler(inputCols=cols, outputCol="features")
    return assembler.transform(df)


def make_dataset_spark(
    spark: SparkSession, parquet_path: str, cfg: dict[str, Any]
) -> tuple[DataFrame, DataFrame]:
    gold = load_gold_spark(spark, parquet_path)
    train, test = split_by_row_id_spark(gold, cfg)
    train = with_feature_vector(train)
    test = with_feature_vector(test)
    return train, test


def make_model_spark(cfg: dict[str, Any]) -> SparkRandomForestRegressor:
    p = cfg["model"]["spark"]
    return SparkRandomForestRegressor(
        numTrees=p["numTrees"],
        maxDepth=p["maxDepth"],
        featureSubsetStrategy=p["featureSubsetStrategy"],
        seed=p["seed"],
        maxBins=p["maxBins"],
        minInstancesPerNode=p["minInstancesPerNode"],
        labelCol="trip_duration_seconds",
        featuresCol="features",
    )


def to_numpy_pairs(df: DataFrame, pred_col: str = "prediction") -> tuple[np.ndarray, np.ndarray]:
    rows = df.select(pred_col, TARGET_COL).collect()
    y_pred = np.array([r[pred_col] for r in rows], dtype="float64")
    y_true = np.array([r[TARGET_COL] for r in rows], dtype="float64")
    return y_true, y_pred


def run_spark_pipeline(
    spark: SparkSession, parquet_path: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """End-to-end PySpark/MLlib ML pipeline execution."""
    from src.benchmark import regression_metrics

    result: dict[str, Any] = {}

    with timed("spark_load") as t:
        train, test = make_dataset_spark(spark, parquet_path, cfg)
        result["n_train"] = train.count()
        result["n_test"] = test.count()
    result["load_time_s"] = t["seconds"]
    result["train_partitions"] = num_partitions(train)

    probe = ExecutorMemoryProbe(spark.sparkContext)
    with timed("spark_train") as t:
        probe.start()
        model = make_model_spark(cfg)
        fitted = model.fit(train)
        probe.stop()
    result["train_time_s"] = t["seconds"]
    result["train_peak_ram_mb"] = probe.peak_used_mb

    with timed("spark_infer") as t:
        scored_test = fitted.transform(test)
        y_true, y_pred = to_numpy_pairs(scored_test)
    result["infer_time_s"] = t["seconds"]

    result["metrics"] = regression_metrics(y_true, y_pred)
    result["predictions"] = y_pred
    result["y_test"] = y_true
    result["model"] = fitted
    return result
