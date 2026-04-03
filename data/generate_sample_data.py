"""Generate synthetic vessel presence data for testing plots.

Creates ~1 year of GPS-like records for several vessels off the Florida coast.
Output: data/raw/vessel_presence.csv
"""

import datetime
import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUTPUT = Path(__file__).resolve().parent / "raw" / "vessel_presence.csv"

# Florida coastal bounds
LAT_MIN, LAT_MAX = 24.5, 31.0
LON_MIN, LON_MAX = -87.5, -79.5

NUM_VESSELS = 40
START = datetime.datetime(2024, 1, 1)
END = datetime.datetime(2024, 12, 31)


def generate_vessel_track(mmsi: int, start: datetime.datetime, days: int):
    """Simulate a random-walk vessel track."""
    # Random starting position within bounds
    lat = np.random.uniform(LAT_MIN + 1, LAT_MAX - 1)
    lon = np.random.uniform(LON_MIN + 1, LON_MAX - 1)

    # ~4 fixes per day (every 6 hours)
    n_fixes = days * 4
    timestamps = [start + datetime.timedelta(hours=6 * i) for i in range(n_fixes)]

    lats, lons, sogs = [], [], []
    for _ in range(n_fixes):
        lat += np.random.normal(0, 0.02)
        lon += np.random.normal(0, 0.02)
        lat = np.clip(lat, LAT_MIN, LAT_MAX)
        lon = np.clip(lon, LON_MIN, LON_MAX)
        sog = max(0, np.random.normal(6, 3))
        lats.append(lat)
        lons.append(lon)
        sogs.append(round(sog, 1))

    return pd.DataFrame({
        "mmsi": mmsi,
        "timestamp": timestamps,
        "latitude": np.round(lats, 5),
        "longitude": np.round(lons, 5),
        "sog": sogs,
    })


def main():
    frames = []
    total_days = (END - START).days
    for i in range(NUM_VESSELS):
        mmsi = 300000000 + i
        # Each vessel active for a random subset of the year
        track_days = random.randint(30, total_days)
        offset = random.randint(0, total_days - track_days)
        track_start = START + datetime.timedelta(days=offset)
        frames.append(generate_vessel_track(mmsi, track_start, track_days))

    df = pd.concat(frames, ignore_index=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(df)} rows ({df['mmsi'].nunique()} vessels) to {OUTPUT}")


if __name__ == "__main__":
    main()
