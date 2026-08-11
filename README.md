# ⚡ Single-Node Processing vs Distributed Processing — Medallion Benchmark

A benchmark comparing **Single-Node Processing** (Pandas / Scikit-Learn) against **Distributed Processing** (PySpark / Spark MLlib) on a Medallion Architecture data pipeline using the **NYC Taxi Dataset** (~12.7M rows, ~2.0 GB raw CSV).

---

## 🎯 Overview & Objective

In data engineering and machine learning, choosing between a single-node engine (Pandas + Scikit-Learn) and a distributed computing framework (PySpark + Spark MLlib) is often guided by intuition rather than empirical evidence. 

This project measures performance metrics across identical workloads:
1. **At what dataset size does PySpark outperform Pandas on single-node hardware?**
2. **What is the real-world overhead of JVM startup, execution graph planning, and serialization in PySpark?**
3. **How do Parquet columnar storage, partitioning, and caching improve I/O speed relative to CSV?**

---

## 💡 Core Architecture & Concepts

### 1. Medallion Data Architecture (Bronze → Silver → Gold)

```
Raw CSV (2GB) ──> Bronze (Parquet) ──> Silver (Cleaned) ──> Gold (Feature Store)
```

- **Bronze (Raw Ingest):** Reads raw CSV (`yellow_tripdata_2015-01.csv`) into schema-enforced Parquet format to enable fast columnar access.
- **Silver (Cleaned & Validated):** Filters out invalid trips:
  - Trip duration outside $[60\text{s}, 86400\text{s}]$ (1 min to 24 hours).
  - Trip distance outside $[0.1, 500]$ miles.
  - Speeds exceeding $120\text{ mph}$.
  - Geographic bounding box within Greater NYC boundaries ($\text{Lon: } [-74.35, -73.70]$, $\text{Lat: } [40.49, 40.92]$).
- **Gold (Feature Store):** Computes derived features:
  - **Temporal Features:** `pickup_hour`, `pickup_dow`, `pickup_month`, `is_weekend`.
  - **Spatial Features:** `haversine_distance` (great-circle distance in kilometers calculated via trigonometry UDFs/vectorized functions).
  - **Partitioning:** Partitioned by `pickup_month` for partition pruning benchmarks.

---

### 2. Apples-to-Apples Parity Framework

To guarantee fairness between Pandas and PySpark:

- **Deterministic Hash Split:** Splitting by `row_id % 5 < 4` (80% train / 20% test). Both engines train on the exact same row subsets down to the individual record ID.
- **Hyperparameter Parity:** Both engines train a `RandomForestRegressor`:
  - `n_estimators` / `numTrees`: `100`
  - `max_depth` / `maxDepth`: `10`
  - `random_state` / `seed`: `42`
- **Instrumentation & Metrics:** Custom high-precision timers (`timed`) measure duration, while process RSS (`RssSampler`) and Spark executor memory probes (`ExecutorMemoryProbe`) track peak RAM footprint.

---

## ⚙️ Data & Execution Process

The execution pipeline consists of 4 modular steps orchestrated by `run_all.sh`:

```
                 ┌─────────────────────────────┐
                 │    1. DE Pipeline (Spark)   │
                 │   Bronze ➔ Silver ➔ Gold    │
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │ 2. Subsets Builder (Pandas) │
                 │    100k ➔ 500k ➔ 1M ➔ Full  │
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │     3. ML Benchmark Suite   │
                 │ Single-Node vs Distributed  │
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │     4. Read I/O Benchmark   │
                 │   CSV vs Parquet vs Cache   │
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  5. Streamlit Dashboard     │
                 │   `streamlit run dashboard` │
                 └─────────────────────────────┘
```

---

## 📊 Recorded Benchmark Results

### 1. ML Pipeline Performance (Single-Node Processing vs Distributed Processing)

*Trained on identical Random Forest Regressor models across progressively larger dataset sizes:*

| Dataset | Engine | Load (s) | Train (s) | Infer (s) | Total (s) | Peak RAM (MB) | Train Rows | Test Rows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100k** | **Pandas** | **0.028** | **4.328** | **0.036** | **4.393** | 433.4 MB | 78,016 | 19,504 |
| **100k** | **PySpark** | 3.045 | 43.950 | 1.011 | 48.147 | Spark Exec | 78,016 | 19,504 |
| **500k** | **Pandas** | **0.065** | **26.755** | **0.093** | **26.916** | 731.7 MB | 389,943 | 97,484 |
| **500k** | **PySpark** | 0.371 | 152.427 | 2.218 | 155.081 | Spark Exec | 389,943 | 97,484 |
| **1M** | **Pandas** | **0.120** | **57.493** | **0.181** | **57.796** | 1,170.1 MB | 779,899 | 194,974 |
| **1M** | **PySpark** | 0.362 | 291.313 | 3.628 | 295.350 | Spark Exec | 779,899 | 194,974 |

> **Key Takeaway:** On single-node hardware, **Pandas is 5x–10x faster** than PySpark for datasets up to 1M rows. PySpark incurs significant overhead from JVM task scheduling, DAG planning, and inter-process communication (IPC) serialization.

---

### 2. Model Accuracy & Mathematical Parity

*Evaluating mean absolute error (MAE), root mean square error (RMSE), and coefficient of determination ($R^2$) on identical test partitions:*

| Dataset | Engine | MAE (sec) | RMSE (sec) | $R^2$ Score |
| :--- | :--- | :---: | :---: | :---: |
| **100k** | Pandas | 162.64 | 277.59 | **0.7491** |
| **100k** | PySpark | 163.86 | 279.11 | **0.7464** |
| **500k** | Pandas | 162.91 | 280.53 | **0.7505** |
| **500k** | PySpark | 164.31 | 283.44 | **0.7453** |
| **1M** | Pandas | 163.06 | 282.42 | **0.7440** |
| **1M** | PySpark | 164.70 | 285.15 | **0.7390** |

> **Key Takeaway:** Model performance is virtually identical ($R^2 \approx 0.745$, variance $<0.7\%$), confirming **100% mathematical parity** between Scikit-Learn and PySpark MLlib algorithms.

---

### 3. Read I/O Storage Benchmark (1M Rows)

*Comparing raw CSV vs. Parquet vs. Partitioned Parquet vs. Caching:*

| Engine | Storage Format / Layer | Read Time (s) | Rows Processed |
| :--- | :--- | :---: | :---: |
| **Pandas** | Raw CSV | 1.264 s | 1,000,000 |
| **Pandas** | Bronze Parquet | 0.901 s | 1,000,000 |
| **Pandas** | Silver Parquet | 0.697 s | 1,000,000 |
| **Pandas** | Gold Parquet | 1.351 s | 1,000,000 |
| **PySpark** | Raw CSV | 4.480 s | 1,000,000 |
| **PySpark** | **Gold Parquet** | **0.289 s** | 1,000,000 |
| **PySpark** | **Partition Pruned (`month=1`)** | **0.241 s** | 12,428,683 |
| **PySpark** | **Spark `.cache()` Cold** | **0.210 s** | 1,000,000 |

> **Key Takeaway:** PySpark shines in I/O operations on columnar data. Reading **Gold Parquet with PySpark is 15.5x faster than reading raw CSV** (`0.289s` vs `4.480s`). Spark's partition pruning allows reading month-specific records across 12.4M rows in just **0.241 seconds**.

---

### 4. Medallion DE Pipeline Execution Timings (12.7M Rows)

*Spark Bronze → Silver → Gold ETL transformation times:*

| Stage | Input Rows | Output Rows | Duration (s) | Description |
| :--- | :---: | :---: | :---: | :--- |
| **Bronze** | 12,748,986 | 12,748,986 | 36.68 s | Ingest raw CSV to typed Parquet |
| **Silver** | 12,748,986 | 12,428,683 | 189.12 s | Filter outliers, bounding box, duration constraints |
| **Gold** | 12,428,683 | 12,428,683 | 574.92 s | Feature engineering (Haversine distance + datetimes) |

---

## 📁 Repository Layout

```
ET2/
├── configs/
│   └── config.yaml           # Central configuration (paths, model params, spark settings)
├── data/
│   ├── raw/                  # Raw NYC Taxi CSV input dataset
│   ├── processed/            # Medallion Bronze & Silver Parquet tables
│   └── features/             # Gold feature store & experiment subsets (100k, 500k, 1m)
├── src/
│   ├── data_pipeline.py      # Medallion ETL (Bronze->Silver->Gold), subsets & synthetic data
│   ├── ml_pipeline.py        # Pandas/scikit-learn & PySpark/MLlib sessions, splits & models
│   ├── benchmark.py          # ML benchmark, read I/O benchmark, metrics calculation & plots
│   └── utils.py              # Shared timers, process RSS tracking, config loaders
├── dashboard/
│   └── app.py                # Interactive Streamlit dashboard
├── notebooks/                # Exploratory analysis notebooks (EDA, results)
├── results/                  # Generated benchmark CSVs and visualization plots
├── Dockerfile / docker-compose.yml
├── run_all.sh                # End-to-end experiment runner script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 📥 Dataset Setup & Download

To run and test the benchmark pipeline on your own machine, download the **NYC Yellow Taxi Trip Data** dataset from Kaggle:

1. **Download Dataset:** [NYC Yellow Taxi Trip Data (Kaggle)](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data)
2. **Save File:** Extract `yellow_tripdata_2015-01.csv` and place it inside the `data/raw/` directory:
   ```bash
   data/raw/yellow_tripdata_2015-01.csv
   ```

---

### 1. Prerequisites & Installation

Ensure Python 3.10+ and Java JDK 8/11/17 (required for PySpark) are installed:

```bash
# Clone the workspace and set up virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### 2. Running the Complete Benchmark Suite

Run the full end-to-end experiment pipeline with a single command:

```bash
bash run_all.sh
```

Or execute individual modules step-by-step:

```bash
# 1. Execute Medallion Data Pipeline (CSV -> Bronze -> Silver -> Gold)
python -m src.data_pipeline

# 2. Build deterministic experiment subsets (100k, 500k, 1m)
python -m src.data_pipeline --build-subsets

# 3. Execute ML Benchmarks (Single-Node vs Distributed Processing)
python -m src.benchmark --sizes 100k 500k 1m

# 4. Execute Read I/O Benchmark (CSV vs Parquet vs Partitioned vs Cached)
python -m src.benchmark --read-benchmark

# 5. Launch Interactive Dashboard
streamlit run dashboard/app.py
```

---

### 3. Launching the Interactive Dashboard

To launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.
