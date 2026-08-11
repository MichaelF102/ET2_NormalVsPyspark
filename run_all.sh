#!/usr/bin/env bash
# End-to-end experiment runner.
# 1. Spark medallion pipeline (CSV -> bronze -> silver -> gold, partitioned)
# 2. Deterministic subsets (100k / 500k / 1m / full)
# 3. Pandas vs PySpark ML benchmark (identical data + hyperparameters)
# 4. CSV vs Parquet vs partitioned read benchmark
set -euo pipefail

cd "$(dirname "$0")"

# Detect python executable in virtualenv if present
if [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

echo "==> 1. DE pipeline (Bronze -> Silver -> Gold)"
$PYTHON -m src.data_pipeline

echo "==> 2. Build experiment subsets"
$PYTHON -m src.data_pipeline --build-subsets

echo "==> 3. ML benchmark (identical RF on both engines)"
$PYTHON -m src.benchmark

echo "==> 4. Read benchmark (CSV vs Parquet vs partitioned vs cached)"
$PYTHON -m src.benchmark --read-benchmark

echo "==> Done. Open the dashboard: streamlit run dashboard/app.py"
