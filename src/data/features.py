"""Maritime-specific feature engineering for AIS track data."""

import numpy as np
import pandas as pd


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized haversine distance in kilometers."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def add_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive per-vessel kinematic features from sequential AIS fixes."""
    results = []
    for mmsi, track in df.groupby("mmsi"):
        track = track.sort_values("timestamp").copy()
        dt = track["timestamp"].diff().dt.total_seconds().replace(0, np.nan)

        # Displacement between consecutive fixes
        track["delta_lat"] = track["latitude"].diff()
        track["delta_lon"] = track["longitude"].diff()
        track["displacement"] = haversine_km(
            track["latitude"].shift(1).values,
            track["longitude"].shift(1).values,
            track["latitude"].values,
            track["longitude"].values,
        )

        # Rate of turn (degrees per second)
        if "heading" in track.columns:
            heading_diff = track["heading"].diff()
            # Normalize to [-180, 180]
            heading_diff = (heading_diff + 180) % 360 - 180
            track["rate_of_turn"] = heading_diff / dt
        elif "cog" in track.columns:
            cog_diff = track["cog"].diff()
            cog_diff = (cog_diff + 180) % 360 - 180
            track["rate_of_turn"] = cog_diff / dt

        # Acceleration (change in SOG per second)
        if "sog" in track.columns:
            track["acceleration"] = track["sog"].diff() / dt

        # Drop first row (no previous fix for diffs)
        track = track.iloc[1:]
        results.append(track)

    return pd.concat(results, ignore_index=True)


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance-to-shore and distance-to-port features.

    Requires a coastline/port dataset. For now, provides placeholder columns
    to be populated with actual geographic data (e.g., from NOAA shapefiles).
    """
    # TODO: Load Florida coastline shapefile and compute nearest-point distances.
    #       For now, initialize with NaN so downstream code knows these need data.
    if "distance_to_shore" not in df.columns:
        df["distance_to_shore"] = np.nan
    if "distance_to_port" not in df.columns:
        df["distance_to_port"] = np.nan
    if "water_depth" not in df.columns:
        df["water_depth"] = np.nan
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical time encodings and weekend flag."""
    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    day = df["timestamp"].dt.dayofyear

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["day_of_year_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * day / 365.25)
    df["is_weekend"] = df["timestamp"].dt.weekday.isin([5, 6]).astype(int)
    return df
