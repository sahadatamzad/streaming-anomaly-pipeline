print("script started")
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
NUM_USERS        = 500
NUM_DAYS         = 30
OUTPUT_DIR       = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

# ── Content catalog ───────────────────────────────────────────────────────────
SHOWS = [
    {"title": "The Blacklist",       "genre": "Drama",   "network": "NBC",      "avg_duration": 42},
    {"title": "Law & Order SVU",     "genre": "Drama",   "network": "NBC",      "avg_duration": 44},
    {"title": "Bravo Housewives",    "genre": "Reality", "network": "Bravo",    "avg_duration": 60},
    {"title": "Top Chef",            "genre": "Reality", "network": "Bravo",    "avg_duration": 60},
    {"title": "Olympic Highlights",  "genre": "Sports",  "network": "NBC",      "avg_duration": 90},
    {"title": "Today Show Clips",    "genre": "News",    "network": "NBC",      "avg_duration": 8},
    {"title": "SNL Sketches",        "genre": "Comedy",  "network": "NBC",      "avg_duration": 5},
    {"title": "Peacock Original A",  "genre": "Drama",   "network": "Peacock",  "avg_duration": 35},
    {"title": "Peacock Original B",  "genre": "Comedy",  "network": "Peacock",  "avg_duration": 28},
    {"title": "E! News",             "genre": "News",    "network": "E!",       "avg_duration": 10},
]

DEVICES    = ["mobile", "desktop", "smart_tv", "tablet"]
AD_FORMATS = ["pre-roll", "mid-roll", "display", "none"]
REGIONS    = ["Northeast", "Southeast", "Midwest", "West", "Southwest"]


# ── Helper: generate one viewing event ───────────────────────────────────────
def generate_event(user_id, event_id, base_date, is_anomaly=False):
    show       = random.choice(SHOWS)
    device     = random.choices(DEVICES, weights=[35, 25, 30, 10])[0]
    region     = random.choice(REGIONS)
    ad_format  = random.choices(AD_FORMATS, weights=[40, 30, 20, 10])[0]

    # Timestamp: cluster around prime time (7–11 PM) with some daytime noise
    hour   = int(np.random.choice(range(6, 24), p=_hour_weights()))
    minute = random.randint(0, 59)
    ts     = base_date + timedelta(hours=hour, minutes=minute)

    # Watch duration (minutes): normally distributed around the show's avg
    avg     = show["avg_duration"]
    std     = avg * 0.3
    watched = max(1, round(np.random.normal(avg, std), 1))

    # Completion rate
    completion = min(1.0, round(watched / avg, 2))

    # Ad impressions scale with watch time; anomalies spike or crash
    if is_anomaly:
        anomaly_type = random.choice(["spike", "drop", "completion_drop"])
        if anomaly_type == "spike":
            ad_impressions = random.randint(50, 200)   # way too high
            completion     = completion                 # normal
        elif anomaly_type == "drop":
            ad_impressions = 0                          # zero monetization
            completion     = completion
        else:
            ad_impressions = random.randint(1, 5)
            completion     = round(random.uniform(0.0, 0.1), 2)  # near-zero
    else:
        base_ads       = max(0, int(watched / 10))     # ~1 ad per 10 min
        ad_impressions = max(0, int(np.random.normal(base_ads, 1)))
        anomaly_type   = None

    return {
        "event_id":       event_id,
        "user_id":        f"U{user_id:04d}",
        "timestamp":      ts,
        "show_title":     show["title"],
        "genre":          show["genre"],
        "network":        show["network"],
        "device":         device,
        "region":         region,
        "ad_format":      ad_format,
        "watch_duration": watched,
        "completion_rate": completion,
        "ad_impressions": ad_impressions,
        "is_anomaly":     is_anomaly,
        "anomaly_type":   anomaly_type,
    }


def _hour_weights():
    """Probability weights for each hour 6–23 (18 hours). Prime time is heavier."""
    weights = [1, 1, 2, 2, 2, 3, 4, 5, 7, 9, 10, 8, 5, 3, 2, 2, 1, 1]
    total   = sum(weights)
    return [w / total for w in weights]


# ── Main generator ────────────────────────────────────────────────────────────
def generate_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    events   = []
    event_id = 1
    start    = datetime(2024, 1, 1)

    for day_offset in range(NUM_DAYS):
        date = start + timedelta(days=day_offset)

        for user_id in range(1, NUM_USERS + 1):
            # Each user watches 1–4 pieces of content per day
            num_views = np.random.poisson(2)
            num_views = max(1, min(num_views, 4))

            for _ in range(num_views):
                # ~3% of events are anomalies
                is_anomaly = random.random() < 0.03
                events.append(generate_event(user_id, event_id, date, is_anomaly))
                event_id += 1

    df = pd.DataFrame(events)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Save ──────────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "viewership_events.csv")
    df.to_csv(csv_path, index=False)

    print(f"✓ Generated {len(df):,} events")
    print(f"✓ Anomalies: {df['is_anomaly'].sum():,} ({df['is_anomaly'].mean()*100:.1f}%)")
    print(f"✓ Saved to: {os.path.abspath(csv_path)}")
    print(f"\nShape: {df.shape}")
    print(df.dtypes)
    print(df.head(3).to_string())

    return df


if __name__ == "__main__":
    generate_dataset()