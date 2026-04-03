"""Visualization utilities for boat tracks, behaviors, and coordination."""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


BEHAVIOR_COLORS = {
    "anchored": "gray",
    "cruising": "blue",
    "fishing": "orange",
    "tourism": "green",
    "transit": "purple",
    "drifting": "red",
}


def plot_tracks(
    tracks: pd.DataFrame,
    color_by: str = "mmsi",
    ax: plt.Axes | None = None,
    title: str = "Vessel Tracks",
) -> plt.Axes:
    """Plot vessel tracks on a lat/lon scatter. Color by vessel ID or behavior."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 8))

    if color_by == "behavior" and "behavior" in tracks.columns:
        for label, color in BEHAVIOR_COLORS.items():
            subset = tracks[tracks["behavior"] == label]
            ax.scatter(subset["longitude"], subset["latitude"], c=color, s=2, label=label, alpha=0.6)
        ax.legend(markerscale=5)
    else:
        vessels = tracks[color_by].unique()
        colors = list(mcolors.TABLEAU_COLORS.values())
        for i, vid in enumerate(vessels):
            subset = tracks[tracks[color_by] == vid]
            ax.plot(subset["longitude"], subset["latitude"], c=colors[i % len(colors)], linewidth=0.8, alpha=0.7)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.set_aspect("equal")
    return ax


def plot_behavior_timeline(
    track: pd.DataFrame,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot behavior classifications over time for a single vessel."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 3))

    behaviors = list(BEHAVIOR_COLORS.keys())
    colors = [BEHAVIOR_COLORS[b] for b in behaviors]
    behavior_to_int = {b: i for i, b in enumerate(behaviors)}

    y = track["behavior"].map(behavior_to_int)
    ax.scatter(track["timestamp"], y, c=track["behavior"].map(BEHAVIOR_COLORS), s=4)
    ax.set_yticks(range(len(behaviors)))
    ax.set_yticklabels(behaviors)
    ax.set_xlabel("Time")
    ax.set_title(f"Behavior Timeline — Vessel {track['mmsi'].iloc[0]}")
    return ax


def plot_coordination_pair(
    track_a: pd.DataFrame,
    track_b: pd.DataFrame,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot two vessel tracks side by side to visualize coordination."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    ax.plot(track_a["longitude"], track_a["latitude"], "b-", linewidth=1, label=f"Vessel {track_a['mmsi'].iloc[0]}")
    ax.plot(track_b["longitude"], track_b["latitude"], "r-", linewidth=1, label=f"Vessel {track_b['mmsi'].iloc[0]}")

    # Mark start/end
    for t, color in [(track_a, "blue"), (track_b, "red")]:
        ax.scatter(t["longitude"].iloc[0], t["latitude"].iloc[0], c=color, marker="^", s=60, zorder=5)
        ax.scatter(t["longitude"].iloc[-1], t["latitude"].iloc[-1], c=color, marker="s", s=60, zorder=5)

    ax.legend()
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Vessel Pair Coordination")
    ax.set_aspect("equal")
    return ax
