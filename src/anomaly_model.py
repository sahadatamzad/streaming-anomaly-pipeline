print("script started")

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.join(BASE_DIR, '..')
DB_PATH   = os.path.join(ROOT_DIR, 'streaming_pipeline.db')
DB_URL    = f"sqlite:///{os.path.abspath(DB_PATH)}"
OUT_DIR   = os.path.join(ROOT_DIR, 'data', 'processed')


# ── Load data from SQLite ─────────────────────────────────────────────────────
def load_data():
    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM viewership_events", engine)
    print(f"✓ Loaded {len(df):,} rows from SQLite")
    return df


# ── Feature engineering ───────────────────────────────────────────────────────
def build_features(df):
    """
    Turn raw events into numeric features the model can use.
    Same logic as parsing SIEM log fields into a feature vector for threat detection.
    """
    fe = df.copy()

    # Time-based features
    fe['timestamp'] = pd.to_datetime(fe['timestamp'])
    fe['hour']      = fe['timestamp'].dt.hour
    fe['dayofweek'] = fe['timestamp'].dt.dayofweek   # 0=Mon, 6=Sun
    fe['is_weekend'] = (fe['dayofweek'] >= 5).astype(int)

    # Encode categoricals as integers
    for col in ['device', 'genre', 'network', 'region', 'ad_format']:
        le = LabelEncoder()
        fe[col + '_enc'] = le.fit_transform(fe[col].astype(str))

    # Ratio feature: ad impressions per minute watched
    fe['ads_per_min'] = fe['ad_impressions'] / (fe['watch_duration'] + 1e-9)

    # Feature matrix — these are the signals the model watches
    feature_cols = [
        'watch_duration',
        'completion_rate',
        'ad_impressions',
        'ads_per_min',
        'hour',
        'is_weekend',
        'device_enc',
        'genre_enc',
        'network_enc',
        'ad_format_enc',
    ]

    X = fe[feature_cols].copy()

    # Scale so no single feature dominates
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"✓ Feature matrix: {X_scaled.shape[0]:,} rows × {X_scaled.shape[1]} features")
    return X_scaled, feature_cols, fe


# ── Train Isolation Forest ────────────────────────────────────────────────────
def train_model(X_scaled, contamination=0.03):
    """
    Isolation Forest: isolates anomalies by randomly partitioning features.
    Anomalies are easier to isolate (shorter average path length in the tree).

    contamination = expected % of anomalies — we set 0.03 to match our 3% injection rate.
    This mirrors tuning a SIEM alert threshold to control false positive rate.
    """
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    print(f"✓ Isolation Forest trained (n_estimators=100, contamination={contamination})")
    return model


# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(model, X_scaled, df_original):
    # Isolation Forest returns -1 for anomaly, 1 for normal
    raw_preds   = model.predict(X_scaled)
    scores      = model.decision_function(X_scaled)  # lower = more anomalous

    # Convert to binary: 1 = anomaly, 0 = normal
    predicted   = (raw_preds == -1).astype(int)
    actual      = df_original['is_anomaly'].astype(int)

    print("\n── Model evaluation ─────────────────────────────────────────────")
    print(classification_report(actual, predicted, target_names=['Normal', 'Anomaly']))

    cm = confusion_matrix(actual, predicted)
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"Confusion matrix:")
    print(f"   True Negatives  (correctly normal):   {tn:>6,}")
    print(f"   False Positives (false alarms):        {fp:>6,}")
    print(f"   False Negatives (missed anomalies):    {fn:>6,}")
    print(f"   True Positives  (caught anomalies):    {tp:>6,}")
    print(f"\n   Precision: {precision:.3f}  ←  of flagged events, how many were real anomalies")
    print(f"   Recall:    {recall:.3f}  ←  of real anomalies, how many did we catch")
    print(f"\n   (In cybersecurity terms: precision = avoiding false alerts,")
    print(f"    recall = not missing real threats — same tradeoff here)")

    return predicted, scores


# ── Save results ──────────────────────────────────────────────────────────────
def save_results(df_original, predicted, scores):
    os.makedirs(OUT_DIR, exist_ok=True)

    results = df_original.copy()
    results['predicted_anomaly'] = predicted
    results['anomaly_score']     = scores   # more negative = more anomalous

    out_path = os.path.join(OUT_DIR, 'scored_events.csv')
    results.to_csv(out_path, index=False)
    print(f"\n✓ Scored dataset saved to: {os.path.abspath(out_path)}")

    # Quick look at top flagged anomalies
    top_anomalies = (
        results[results['predicted_anomaly'] == 1]
        .sort_values('anomaly_score')
        .head(5)[['event_id', 'show_title', 'network', 'watch_duration',
                  'ad_impressions', 'completion_rate', 'anomaly_type', 'anomaly_score']]
    )
    print("\n── Top 5 most anomalous events ──────────────────────────────────")
    print(top_anomalies.to_string(index=False))

    return results


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df              = load_data()
    X_scaled, cols, df_fe = build_features(df)
    model           = train_model(X_scaled, contamination=0.03)
    predicted, scores = evaluate(model, X_scaled, df)
    results         = save_results(df, predicted, scores)
    print("\n✓ anomaly_model.py complete")