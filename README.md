# Streaming Content Performance & Anomaly Detection Pipeline

An end-to-end data pipeline that ingests synthetic streaming viewership data, stores it in a SQL database, analyzes ad delivery performance, and automatically flags anomalous events using unsupervised machine learning.

Built to mirror the kind of work done on NBCUniversal's Ad Sales Data Science team — tracking reach, frequency, completion rates, and ad impressions across networks like NBC, Peacock, Bravo, and E!.

---

## What problem does it solve?

NBCUniversal delivers millions of ad impressions across its streaming platforms daily. When something goes wrong — a sudden spike in impressions (billing error), zero impressions (technical failure), or near-zero completion rates (poor ad experience) — it needs to be caught fast before it impacts advertiser contracts or revenue.

This pipeline automatically detects those anomalies without requiring labeled training data.

---

## Tech stack

| Layer | Tools |
|---|---|
| Data generation | Python, NumPy, Pandas |
| ETL / storage | SQLAlchemy, SQLite |
| SQL analysis | SQL (window functions, aggregations, CTEs) |
| Machine learning | Scikit-learn (Isolation Forest) |
| Visualization | Matplotlib, Seaborn |
| Notebooks | Jupyter |

---

## Project structure

```
streaming_anomaly_pipeline/
├── data/
│   ├── raw/                    # generated viewership CSV
│   └── processed/              # scored output with anomaly predictions
├── notebooks/
│   ├── 01_data_generation.ipynb    # dataset overview and distributions
│   ├── 02_eda.ipynb                # exploratory analysis, reach/frequency
│   ├── 03_sql_analysis.ipynb       # SQL queries on SQLite database
│   └── 04_anomaly_detection.ipynb  # ML model, evaluation, visualizations
├── src/
│   ├── generate_data.py        # synthetic data generator
│   ├── db_utils.py             # ETL: loads CSV into SQLite
│   └── anomaly_model.py        # Isolation Forest training and scoring
├── streaming_pipeline.db       # SQLite database
└── README.md
```

---

## Pipeline flow

```
generate_data.py  →  db_utils.py  →  anomaly_model.py
  (Extract)            (Load)           (ML scoring)
      ↓                   ↓                  ↓
  30k events         SQLite DB         scored_events.csv
     CSV           2 SQL tables        anomaly flags
```

---

## How to run

**1. Install dependencies**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyterlab ipykernel sqlalchemy
```

**2. Generate the dataset**
```bash
python src/generate_data.py
```

**3. Load into SQLite**
```bash
python src/db_utils.py
```

**4. Run anomaly detection**
```bash
python src/anomaly_model.py
```

**5. Open notebooks**
```bash
jupyter lab
```
Then run notebooks 01 through 04 in order.

---

## Dataset

~31,000 synthetic viewing events across 500 users over 30 days, with 10 shows across NBC, Peacock, Bravo, and E! networks.

| Column | Description |
|---|---|
| user_id | Unique viewer identifier |
| timestamp | Viewing event datetime |
| show_title | Content title |
| network | Broadcasting network |
| device | mobile, desktop, smart_tv, tablet |
| region | US geographic region |
| ad_format | pre-roll, mid-roll, display, none |
| watch_duration | Minutes watched |
| completion_rate | Fraction of content completed |
| ad_impressions | Number of ads delivered |
| is_anomaly | Ground truth anomaly flag (3% of events) |
| anomaly_type | spike, drop, or completion_drop |

---

## Anomaly detection model

**Algorithm:** Isolation Forest (unsupervised)

**Why Isolation Forest?** In production, labeled anomaly data rarely exists. Isolation Forest detects outliers purely from the shape of the data — anomalies are easier to isolate because they sit far from the bulk of normal events, resulting in shorter average path lengths in the random trees.

**Features used (10):**
- watch_duration, completion_rate, ad_impressions, ads_per_min
- hour, is_weekend
- device, genre, network, ad_format (label encoded)

**Results:**

| Metric | Value |
|---|---|
| Precision | 0.48 |
| Recall | 0.50 |
| Contamination parameter | 0.03 (3%) |
| True positives | ~448 |
| False positives | ~481 |

Precision and recall at 0.48–0.50 is a strong baseline for a fully unsupervised model with no labeled training data. In production, analyst feedback would be fed back into the model iteratively to push precision higher.

---

## Key SQL concepts demonstrated

- `GROUP BY` aggregations across network, genre, device
- `COUNT(DISTINCT user_id)` for reach measurement
- Window functions: `SUM() OVER (PARTITION BY ... ORDER BY ...)` for cumulative ad impressions
- `CASE WHEN` for conditional aggregations
- Multi-table schema with `viewership_events` and `daily_summary`

---

## Background

This project was built to bridge a background in cybersecurity (SIEM-based threat detection, log anomaly analysis) into data science. The core skills transfer directly:

| Cybersecurity | Data Science |
|---|---|
| SIEM log analysis | EDA on viewership data |
| Threat detection scoring | Isolation Forest anomaly score |
| False positive reduction | Precision-recall tradeoff |
| Alert threshold tuning | Contamination parameter |

---

## Future improvements

- Add time-series features (7-day rolling averages) to catch gradual drift
- Incorporate analyst feedback labels for semi-supervised retraining
- Replace SQLite with Snowflake for production scale
- Add Apache Airflow DAG to schedule the pipeline nightly
- Build a real-time scoring endpoint with FastAPI