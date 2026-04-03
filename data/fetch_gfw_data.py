"""Fetch vessel presence, fishing events, and encounter data from the
Global Fishing Watch API for Florida coastal waters.

Requires:
    pip install gfw-api-python-client pandas

Authentication:
    Set the GFW_API_ACCESS_TOKEN environment variable, or pass --token on the CLI.
    Register at https://globalfishingwatch.org/our-apis/ to obtain a token.

Usage:
    python data/fetch_gfw_data.py --start 2024-01-01 --end 2024-12-31
    python data/fetch_gfw_data.py --start 2024-01-01 --end 2024-12-31 --token YOUR_TOKEN
    python data/fetch_gfw_data.py --fetch fishing encounters presence --start 2024-06-01 --end 2024-09-01
"""

import argparse
import asyncio
import datetime
import os
import sys
from pathlib import Path

import pandas as pd

try:
    import gfwapiclient as gfw
except ImportError:
    sys.exit(
        "gfw-api-python-client is not installed. Run:\n"
        "  pip install gfw-api-python-client"
    )

# Florida coastal bounding box (matches configs/default.yaml)
FLORIDA_BBOX = {
    "lat_min": 24.5,
    "lat_max": 31.0,
    "lon_min": -87.5,
    "lon_max": -79.5,
}

# GeoJSON polygon for the bounding box (lon/lat order per GeoJSON spec)
FLORIDA_GEOJSON = {
    "type": "Polygon",
    "coordinates": [[
        [FLORIDA_BBOX["lon_min"], FLORIDA_BBOX["lat_min"]],
        [FLORIDA_BBOX["lon_max"], FLORIDA_BBOX["lat_min"]],
        [FLORIDA_BBOX["lon_max"], FLORIDA_BBOX["lat_max"]],
        [FLORIDA_BBOX["lon_min"], FLORIDA_BBOX["lat_max"]],
        [FLORIDA_BBOX["lon_min"], FLORIDA_BBOX["lat_min"]],
    ]],
}

# GFW dataset identifiers
FISHING_EVENTS_DATASET = "public-global-fishing-events:latest"
ENCOUNTER_EVENTS_DATASET = "public-global-encounters-events:latest"
PRESENCE_DATASET = "public-global-presence:latest"
FISHING_EFFORT_DATASET = "public-global-fishing-effort:latest"

OUTPUT_DIR = Path(__file__).resolve().parent / "raw"


def date_chunks(start: datetime.date, end: datetime.date, max_days: int = 366):
    """Yield (chunk_start, chunk_end) pairs no longer than max_days.

    The GFW API limits requests to 366-day windows.
    """
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + datetime.timedelta(days=max_days - 1), end)
        yield cursor, chunk_end
        cursor = chunk_end + datetime.timedelta(days=1)


async def fetch_fishing_events(
    client: gfw.Client,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch apparent fishing events within the Florida bounding box."""
    print(f"Fetching fishing events {start_date} to {end_date} ...")
    frames = []

    for chunk_start, chunk_end in date_chunks(
        datetime.date.fromisoformat(start_date),
        datetime.date.fromisoformat(end_date),
    ):
        result = await client.events.get_all_events(
            datasets=[FISHING_EVENTS_DATASET],
            start_date=str(chunk_start),
            end_date=str(chunk_end),
            geometry=FLORIDA_GEOJSON,
        )
        df = result.df()
        if df is not None and not df.empty:
            frames.append(df)
            print(f"  {chunk_start} – {chunk_end}: {len(df)} events")
        else:
            print(f"  {chunk_start} – {chunk_end}: 0 events")

    if not frames:
        print("  No fishing events found.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total fishing events: {len(combined)}")
    return combined


async def fetch_encounter_events(
    client: gfw.Client,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch vessel encounter (rendezvous) events within the Florida bounding box."""
    print(f"Fetching encounter events {start_date} to {end_date} ...")
    frames = []

    for chunk_start, chunk_end in date_chunks(
        datetime.date.fromisoformat(start_date),
        datetime.date.fromisoformat(end_date),
    ):
        result = await client.events.get_all_events(
            datasets=[ENCOUNTER_EVENTS_DATASET],
            start_date=str(chunk_start),
            end_date=str(chunk_end),
            geometry=FLORIDA_GEOJSON,
        )
        df = result.df()
        if df is not None and not df.empty:
            frames.append(df)
            print(f"  {chunk_start} – {chunk_end}: {len(df)} encounters")
        else:
            print(f"  {chunk_start} – {chunk_end}: 0 encounters")

    if not frames:
        print("  No encounter events found.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total encounter events: {len(combined)}")
    return combined


async def fetch_vessel_presence(
    client: gfw.Client,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch AIS vessel presence data (4Wings API) for the Florida bounding box."""
    print(f"Fetching vessel presence {start_date} to {end_date} ...")
    frames = []

    for chunk_start, chunk_end in date_chunks(
        datetime.date.fromisoformat(start_date),
        datetime.date.fromisoformat(end_date),
    ):
        result = await client.fourwings.create_ais_presence_report(
            spatial_resolution="LOW",
            temporal_resolution="MONTHLY",
            group_by="VESSEL_ID",
            start_date=str(chunk_start),
            end_date=str(chunk_end),
            geojson=FLORIDA_GEOJSON,
        )
        df = result.df()
        if df is not None and not df.empty:
            frames.append(df)
            print(f"  {chunk_start} – {chunk_end}: {len(df)} rows")
        else:
            print(f"  {chunk_start} – {chunk_end}: 0 rows")

    if not frames:
        print("  No vessel presence data found.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total vessel presence rows: {len(combined)}")
    return combined


async def main_async(args):
    token = args.token or os.environ.get("GFW_API_ACCESS_TOKEN")
    if not token:
        sys.exit(
            "No API token provided. Either:\n"
            "  1. Set GFW_API_ACCESS_TOKEN environment variable\n"
            "  2. Pass --token YOUR_TOKEN on the command line\n"
            "Register at https://globalfishingwatch.org/our-apis/ to get a token."
        )

    client = gfw.Client(access_token=token)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fetch_targets = args.fetch

    if "fishing" in fetch_targets:
        fishing_df = await fetch_fishing_events(client, args.start, args.end)
        if not fishing_df.empty:
            path = OUTPUT_DIR / "gfw_fishing_events.csv"
            fishing_df.to_csv(path, index=False)
            print(f"Saved: {path}\n")

    if "encounters" in fetch_targets:
        encounters_df = await fetch_encounter_events(client, args.start, args.end)
        if not encounters_df.empty:
            path = OUTPUT_DIR / "gfw_encounter_events.csv"
            encounters_df.to_csv(path, index=False)
            print(f"Saved: {path}\n")

    if "presence" in fetch_targets:
        presence_df = await fetch_vessel_presence(client, args.start, args.end)
        if not presence_df.empty:
            path = OUTPUT_DIR / "gfw_vessel_presence.csv"
            presence_df.to_csv(path, index=False)
            print(f"Saved: {path}\n")

    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Global Fishing Watch data for Florida coastal waters",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date (ISO format, e.g. 2024-01-01)",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date (ISO format, e.g. 2024-12-31)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="GFW API access token (or set GFW_API_ACCESS_TOKEN env var)",
    )
    parser.add_argument(
        "--fetch",
        nargs="+",
        choices=["fishing", "encounters", "presence"],
        default=["fishing", "encounters", "presence"],
        help="Which datasets to fetch (default: all three)",
    )
    args = parser.parse_args()

    # Validate dates
    try:
        datetime.date.fromisoformat(args.start)
        datetime.date.fromisoformat(args.end)
    except ValueError:
        sys.exit("Dates must be ISO format: YYYY-MM-DD")

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
