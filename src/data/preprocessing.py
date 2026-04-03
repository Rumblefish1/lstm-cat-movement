"""Preprocessing pipeline for AIS boat tracks and environmental covariates."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_ais(path: str, bounds: dict | None = None) -> pd.DataFrame:
    """Load AIS data and optionally filter to a geographic bounding box."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    if bounds:
        df = df[
            (df["latitude"] >= bounds["lat_min"])
            & (df["latitude"] <= bounds["lat_max"])
            & (df["longitude"] >= bounds["lon_min"])
            & (df["longitude"] <= bounds["lon_max"])
        ]
    return df


def load_covariates(path: str) -> pd.DataFrame:
    """Load environmental covariates (weather, fish density, tourism, sea state)."""
    return pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp")


def merge_covariates(ais: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """Merge AIS tracks with environmental data on nearest timestamp."""
    return pd.merge_asof(
        ais,
        covariates,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta("1h"),
    )


def filter_short_tracks(df: pd.DataFrame, min_length: int) -> pd.DataFrame:
    """Remove vessel tracks shorter than min_length fixes."""
    lengths = df.groupby("mmsi").size()
    valid = lengths[lengths >= min_length].index
    return df[df["mmsi"].isin(valid)]


def fit_scalers(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, StandardScaler]]:
    """Standard-scale selected feature columns. Returns scaled df + scaler dict."""
    scalers = {}
    df = df.copy()
    for col in feature_cols:
        scaler = StandardScaler()
        df[col] = scaler.fit_transform(df[[col]])
        scalers[col] = scaler
    return df, scalers


def preprocess_pipeline(
    ais_path: str,
    covariates_path: str,
    feature_cols: list[str],
    bounds: dict | None = None,
    min_track_length: int = 60,
) -> tuple[pd.DataFrame, dict[str, StandardScaler]]:
    """Full pipeline: load, merge, engineer features, filter, scale."""
    from src.data.features import add_kinematic_features, add_spatial_features, add_temporal_features

    ais = load_ais(ais_path, bounds)
    covariates = load_covariates(covariates_path)
    df = merge_covariates(ais, covariates)

    df = add_kinematic_features(df)
    df = add_spatial_features(df)
    df = add_temporal_features(df)
    df = filter_short_tracks(df, min_track_length)

    df, scalers = fit_scalers(df, feature_cols)
    return df, scalers
