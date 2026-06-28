print("script started")

import pandas as pd
from sqlalchemy import create_engine, text
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.join(BASE_DIR, '..')
CSV_PATH  = os.path.join(ROOT_DIR, 'data', 'raw', 'viewership_events.csv')
DB_PATH   = os.path.join(ROOT_DIR, 'streaming_pipeline.db')
DB_URL    = f"sqlite:///{os.path.abspath(DB_PATH)}"


# ── Load CSV ──────────────────────────────────────────────────────────────────
def load_csv():
    df = pd.read_csv(CSV_PATH, parse_dates=['timestamp'])
    print(f"✓ Loaded CSV: {len(df):,} rows")
    return df


# ── Write to SQLite ───────────────────────────────────────────────────────────
def write_to_db(df):
    engine = create_engine(DB_URL)

    # Main events table
    df.to_sql('viewership_events', engine, if_exists='replace', index=False)
    print(f"✓ Written to table: viewership_events")

    # Aggregated daily summary table (useful for SQL practice)
    daily = (
        df.groupby(['timestamp', 'network', 'genre'])
        .agg(
            total_views     = ('event_id',       'count'),
            avg_watch_min   = ('watch_duration',  'mean'),
            avg_completion  = ('completion_rate', 'mean'),
            total_ad_impr   = ('ad_impressions',  'sum'),
            anomaly_count   = ('is_anomaly',      'sum'),
        )
        .reset_index()
    )
    # Floor timestamp to date only for the summary
    daily['date'] = pd.to_datetime(daily['timestamp']).dt.date
    daily = daily.drop(columns=['timestamp'])

    daily.to_sql('daily_summary', engine, if_exists='replace', index=False)
    print(f"✓ Written to table: daily_summary ({len(daily):,} rows)")

    return engine


# ── Verify ────────────────────────────────────────────────────────────────────
def verify_db(engine):
    with engine.connect() as conn:
        tables = conn.execute(text(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )).fetchall()
        print(f"\n── Tables in DB ─────────────────────────────")
        for t in tables:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {t[0]}")).scalar()
            print(f"   {t[0]:<25} {count:>8,} rows")

        print(f"\n── Sample query: top 5 networks by ad impressions ──")
        result = conn.execute(text("""
            SELECT network,
                   COUNT(*)              AS total_views,
                   SUM(ad_impressions)   AS total_ad_impressions,
                   ROUND(AVG(completion_rate), 3) AS avg_completion
            FROM viewership_events
            GROUP BY network
            ORDER BY total_ad_impressions DESC
            LIMIT 5
        """)).fetchall()
        for row in result:
            print(f"   {row[0]:<12} views={row[1]:>6,}  ads={row[2]:>7,}  completion={row[3]}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df     = load_csv()
    engine = write_to_db(df)
    verify_db(engine)
    print(f"\n✓ Database ready at: {os.path.abspath(DB_PATH)}")