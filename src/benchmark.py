"""Benchmarking Suite — ML Experiments, Read I/O Comparisons, Metrics, and Plotting.

Combines ML comparison, full-pipeline per-stage timing, CSV vs Parquet read benchmarking, and visualization.
"""
from __future__ import annotations

import argparse
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_pipeline import (
    build_all_subsets,
    clean_pandas,
    clean_spark,
    fe_pandas,
    fe_spark,
)
from src.ml_pipeline import (
    ExecutorMemoryProbe,
    build_spark_session,
    make_model_sklearn,
    make_model_spark,
    run_sklearn_pipeline,
    run_spark_pipeline,
    split_by_row_id,
    split_by_row_id_spark,
    to_numpy_pairs,
    to_xy,
    with_feature_vector,
)
from src.utils import load_config, result_path, timed, track_peak_rss

try:
    plt.style.use("seaborn-v0_8-darkgrid")
except OSError:
    plt.style.use("ggplot")

SIZE_ORDER = ["100k", "500k", "1m", "full"]


# --------------------------------------------------------------------------- #
# 1. Evaluation Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, and R^2 computation for regression evaluation."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


# --------------------------------------------------------------------------- #
# 2. Plotting Utilities
# --------------------------------------------------------------------------- #
def _read_results(cfg: dict[str, Any], name: str) -> pd.DataFrame:
    path = os.path.join(cfg["paths"]["results_dir"], name)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "dataset" in df.columns:
        df["dataset"] = pd.Categorical(df["dataset"], categories=SIZE_ORDER, ordered=True)
        df = df.sort_values("dataset")
    return df


def plot_benchmarks(cfg: dict[str, Any], save: bool = True) -> list[str]:
    """Generate plots for ML benchmark metrics, training time, and memory usage."""
    bench = _read_results(cfg, "benchmarks.csv")
    metrics = _read_results(cfg, "model_metrics.csv")
    res_dir = cfg["paths"]["results_dir"]
    os.makedirs(res_dir, exist_ok=True)

    figures: list[str] = []

    if not bench.empty and "engine" in bench:
        pivot = bench.pivot(index="dataset", columns="engine", values="total_time_s")
        if pivot.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            pivot.plot(marker="o", ax=ax)
            ax.set_title("Total pipeline time vs dataset size")
            ax.set_ylabel("Seconds (lower is better)")
            ax.set_xlabel("Dataset size")
            if save:
                p = os.path.join(res_dir, "training_time.png")
                fig.savefig(p, bbox_inches="tight")
                figures.append(p)
            plt.close(fig)

        pivot_mem = bench.pivot(index="dataset", columns="engine", values="train_peak_ram_mb")
        if pivot_mem.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            pivot_mem.plot(marker="o", ax=ax)
            ax.set_title("Peak training RAM vs dataset size")
            ax.set_ylabel("RAM (MB)")
            ax.set_xlabel("Dataset size")
            if save:
                p = os.path.join(res_dir, "memory_usage.png")
                fig.savefig(p, bbox_inches="tight")
                figures.append(p)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        bench.pivot(index="dataset", columns="engine", values="load_time_s").plot(
            marker="o", ax=ax
        )
        ax.set_title("Data load time (identical gold parquet)")
        ax.set_ylabel("Seconds")
        if save:
            p = os.path.join(res_dir, "load_time.png")
            fig.savefig(p, bbox_inches="tight")
            figures.append(p)
        plt.close(fig)

    if not metrics.empty and "engine" in metrics:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, col in zip(axes, ["mae", "rmse", "r2"]):
            metrics.pivot(index="dataset", columns="engine", values=col).plot(
                marker="o", ax=ax
            )
            ax.set_title(f"{col} by engine")
        fig.tight_layout()
        if save:
            p = os.path.join(res_dir, "model_metrics.png")
            fig.savefig(p, bbox_inches="tight")
            figures.append(p)
        plt.close(fig)

    if figures:
        print("[plots] wrote:", ", ".join(figures))
    return figures


def plot_read_benchmark(cfg: dict[str, Any], save: bool = True) -> list[str]:
    """Generate bar chart comparing CSV vs Parquet vs Partitioned read time."""
    df = _read_results(cfg, "read_benchmark.csv")
    res_dir = cfg["paths"]["results_dir"]
    os.makedirs(res_dir, exist_ok=True)
    figures: list[str] = []

    if df.empty:
        return figures

    fig, ax = plt.subplots(figsize=(10, 5))
    for engine in df["engine"].unique():
        sub = df[df["engine"] == engine]
        ax.bar(
            [f"{e}\n{engine}" for e in sub["source"]],
            sub["read_time_s"],
            label=engine,
            alpha=0.7,
        )
    ax.set_ylabel("Seconds")
    ax.set_title("Read time: CSV vs Parquet vs Partitioned Parquet")
    ax.legend()
    plt.xticks(rotation=20)
    fig.tight_layout()
    if save:
        p = os.path.join(res_dir, "read_time.png")
        fig.savefig(p, bbox_inches="tight")
        figures.append(p)
    plt.close(fig)
    return figures


# --------------------------------------------------------------------------- #
# 3. ML Benchmark Driver
# --------------------------------------------------------------------------- #
def _subset_path(cfg: dict[str, Any], label: str) -> str:
    return os.path.join(cfg["paths"]["subsets_dir"], f"gold_subset_{label}.parquet")


def _raw_subset_path(cfg: dict[str, Any], label: str) -> str:
    return os.path.join(cfg["paths"]["subsets_dir"], f"raw_subset_{label}.csv")


def run_ml_benchmark(
    cfg: dict[str, Any],
    labels: list[str],
    engines: list[str],
    spark=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    close_spark = spark is None and "spark" in engines

    if close_spark:
        spark = build_spark_session(cfg)

    try:
        for label in labels:
            gold_path = _subset_path(cfg, label)
            for engine in engines:
                print(f"[benchmark] {label} / {engine}: train ...")
                with timed(f"{label}/{engine}/total") as t:
                    if engine == "pandas":
                        res = run_sklearn_pipeline(gold_path, cfg)
                    elif engine == "spark":
                        res = run_spark_pipeline(spark, gold_path, cfg)
                    else:
                        raise ValueError(f"unknown engine {engine}")

                row: dict[str, Any] = {
                    "dataset": label,
                    "engine": engine,
                    "load_time_s": round(res["load_time_s"], 3),
                    "train_time_s": round(res["train_time_s"], 3),
                    "infer_time_s": round(res["infer_time_s"], 3),
                    "total_time_s": round(t["seconds"], 3),
                    "train_peak_ram_mb": round(res["train_peak_ram_mb"], 1),
                    "n_train": res["n_train"],
                    "n_test": res["n_test"],
                    "partitions": res.get("train_partitions", 1),
                }
                rows.append(row)
                metrics_rows.append(
                    {
                        "dataset": label,
                        "engine": engine,
                        **res["metrics"],
                    }
                )
    finally:
        if close_spark:
            spark.stop()

    return pd.DataFrame(rows), pd.DataFrame(metrics_rows)


def run_full_pipeline_benchmark(
    cfg: dict[str, Any],
    labels: list[str],
    engines: list[str],
    spark=None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    close_spark = spark is None and "spark" in engines

    if close_spark:
        spark = build_spark_session(cfg)

    try:
        for label in labels:
            raw_path = _raw_subset_path(cfg, label)
            for engine in engines:
                print(f"[full-pipeline] {label} / {engine} ...")
                rec: dict[str, Any] = {"dataset": label, "engine": engine}

                if engine == "pandas":
                    with timed("load_csv") as t:
                        raw = pd.read_csv(raw_path)
                    rec["load_time_s"] = t["seconds"]
                    with timed("clean") as t:
                        cleaned = clean_pandas(raw, cfg)
                    rec["clean_time_s"] = t["seconds"]
                    with timed("fe") as t:
                        gold = fe_pandas(cleaned, cfg)
                    rec["fe_time_s"] = t["seconds"]
                    with timed("split") as t:
                        train, test = split_by_row_id(gold, cfg)
                    rec["split_time_s"] = t["seconds"]
                    X_train, y_train = to_xy(train)
                    X_test, y_test = to_xy(test)

                    with timed("train") as t, track_peak_rss() as sampler:
                        model = make_model_sklearn(cfg)
                        model.fit(X_train, y_train)
                    rec["train_time_s"] = t["seconds"]
                    rec["train_peak_ram_mb"] = sampler.peak_mb
                    with timed("infer") as t:
                        y_pred = model.predict(X_test)
                    rec["infer_time_s"] = t["seconds"]
                    rec.update(regression_metrics(y_test, y_pred))

                elif engine == "spark":
                    with timed("load_csv") as t:
                        raw = spark.read.format("csv").options(header=True).load(raw_path)
                        raw.count()
                    rec["load_time_s"] = t["seconds"]
                    with timed("clean") as t:
                        cleaned = clean_spark(raw, cfg)
                        cleaned.count()
                    rec["clean_time_s"] = t["seconds"]
                    with timed("fe") as t:
                        gold = fe_spark(cleaned, cfg)
                        gold.count()
                    rec["fe_time_s"] = t["seconds"]
                    with timed("split") as t:
                        train, test = split_by_row_id_spark(gold, cfg)
                    rec["split_time_s"] = t["seconds"]
                    train = with_feature_vector(train)
                    test = with_feature_vector(test)

                    probe = ExecutorMemoryProbe(spark.sparkContext)
                    with timed("train") as t:
                        probe.start()
                        model = make_model_spark(cfg)
                        fitted = model.fit(train)
                        probe.stop()
                    rec["train_time_s"] = t["seconds"]
                    rec["train_peak_ram_mb"] = probe.peak_used_mb
                    with timed("infer") as t:
                        scored = fitted.transform(test)
                        y_true, y_pred = to_numpy_pairs(scored)
                    rec["infer_time_s"] = t["seconds"]
                    rec.update(regression_metrics(y_true, y_pred))
                else:
                    raise ValueError(f"unknown engine {engine}")

                rows.append(rec)
    finally:
        if close_spark:
            spark.stop()

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Read Benchmark Driver
# --------------------------------------------------------------------------- #
def run_read_benchmark(cfg: dict[str, Any]) -> pd.DataFrame:
    """Benchmark read speeds: CSV vs Parquet vs Partitioned vs Cached."""
    rows: list[dict[str, Any]] = []
    sources = {
        "csv": cfg["data"]["raw_csv"],
        "bronze": f"{cfg['paths']['bronze_dir']}/bronze.parquet",
        "silver": f"{cfg['paths']['silver_dir']}/silver.parquet",
        "gold": f"{cfg['paths']['gold_dir']}/gold.parquet",
        "gold_partitioned": f"{cfg['paths']['gold_dir']}/gold_partitioned",
    }
    cap_cfg = int(cfg["read_benchmark"]["rows"])
    cap = None if cap_cfg <= 0 else cap_cfg

    # Pandas reads
    for label, path in sources.items():
        if not os.path.exists(path):
            print(f"[read_benchmark] skipping pandas/{label}: missing {path}")
            continue
        with timed("read") as t:
            if label == "csv":
                df = pd.read_csv(path, nrows=cap)
            else:
                df = pd.read_parquet(path)
                if cap is not None:
                    df = df.head(cap)
        rows.append(
            {
                "engine": "pandas",
                "source": label,
                "read_time_s": round(t["seconds"], 3),
                "rows": len(df),
            }
        )

    # Spark reads
    spark = build_spark_session(cfg)
    try:
        for label, path in sources.items():
            if not os.path.exists(path):
                print(f"[read_benchmark] skipping spark/{label}: missing {path}")
                continue
            with timed("read") as t:
                if label == "csv":
                    df = spark.read.format("csv").options(header=True).load(path)
                    if cap is not None:
                        df = df.limit(cap)
                else:
                    df = spark.read.parquet(path)
                    if cap is not None:
                        df = df.limit(cap)
                n = df.count()
            rows.append(
                {
                    "engine": "spark",
                    "source": label,
                    "read_time_s": round(t["seconds"], 3),
                    "rows": n,
                    "partitions": df.rdd.getNumPartitions(),
                }
            )

        # Partition Pruning test
        part_path = sources["gold_partitioned"]
        if os.path.exists(part_path):
            with timed("read") as t:
                df = spark.read.parquet(part_path).filter("pickup_month = 1")
                n = df.count()
            rows.append(
                {
                    "engine": "spark",
                    "source": "gold_month=1 (pruned)",
                    "read_time_s": round(t["seconds"], 3),
                    "rows": n,
                    "partitions": df.rdd.getNumPartitions(),
                }
            )

        # Cache test
        gold_path = sources["gold"]
        if os.path.exists(gold_path):
            base = spark.read.parquet(gold_path)
            if cap is not None:
                base = base.limit(cap)
            repeat = int(cfg["read_benchmark"]["cache_repeat"])

            with timed("cold_read") as t:
                base.count()
            cold = t["seconds"]

            cached = base.cache()
            with timed("warm_read") as t:
                for _ in range(repeat):
                    cached.count()
            warm_avg = t["seconds"] / repeat

            rows.append(
                {
                    "engine": "spark",
                    "source": "gold.cache() cold",
                    "read_time_s": round(cold, 3),
                    "rows": base.count(),
                }
            )
            rows.append(
                {
                    "engine": "spark",
                    "source": "gold.cache() warm (avg)",
                    "read_time_s": round(warm_avg, 3),
                    "rows": base.count(),
                }
            )
    finally:
        spark.stop()

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# CLI Entrypoint
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmarking Suite")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--sizes", nargs="*", default=None, help="subset labels, e.g. 100k 500k 1m full")
    ap.add_argument("--engines", nargs="*", default=None, choices=["pandas", "spark"])
    ap.add_argument("--full-pipeline", action="store_true", help="run full pipeline timing benchmark")
    ap.add_argument("--read-benchmark", action="store_true", help="run I/O read benchmark")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.read_benchmark:
        df = run_read_benchmark(cfg)
        out = result_path(cfg["paths"]["results_dir"], "read_benchmark.csv")
        df.to_csv(out, index=False)
        print(f"[read_benchmark] -> {out}")
        plot_read_benchmark(cfg)
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(df.to_string(index=False))
        return

    labels = args.sizes or list(cfg["experiment"]["sizes"].keys())
    engines = args.engines or cfg["experiment"]["engines"]

    build_all_subsets(cfg, labels)

    if args.full_pipeline:
        df = run_full_pipeline_benchmark(cfg, labels, engines)
        out = result_path(cfg["paths"]["results_dir"], "pipeline_benchmark.csv")
        df.to_csv(out, index=False)
        print(f"[benchmark] full-pipeline results -> {out}")
    else:
        bench_df, metrics_df = run_ml_benchmark(cfg, labels, engines)
        bench_out = result_path(cfg["paths"]["results_dir"], "benchmarks.csv")
        metrics_out = result_path(cfg["paths"]["results_dir"], "model_metrics.csv")
        bench_df.to_csv(bench_out, index=False)
        metrics_df.to_csv(metrics_out, index=False)
        print(f"[benchmark] benchmarks -> {bench_out}")
        print(f"[benchmark] model metrics -> {metrics_out}")

        plot_benchmarks(cfg)

        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(bench_df.to_string(index=False))
            print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
