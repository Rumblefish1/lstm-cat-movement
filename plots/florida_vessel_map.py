"""Plot vessel activity positions on a proper map of Florida using Cartopy."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

INPUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "gfw_vessel_presence.csv"
OUTPUT = Path(__file__).resolve().parent / "florida_vessel_map.png"


def main():
    df = pd.read_csv(INPUT)
    print(f"Loaded {len(df):,} rows, {df['vessel_id'].nunique():,} vessels")

    fig = plt.figure(figsize=(14, 16))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    # Florida region with some padding
    ax.set_extent([-88.0, -79.0, 24.0, 31.5], crs=ccrs.PlateCarree())

    # Map features
    ax.add_feature(cfeature.LAND, facecolor="#e8e4d8", edgecolor="none")
    ax.add_feature(cfeature.OCEAN, facecolor="#c6dbef")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle="--", edgecolor="#666666")
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#888888")
    ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="#6baed6")
    ax.add_feature(cfeature.LAKES, facecolor="#c6dbef", edgecolor="#6baed6", linewidth=0.3)

    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    # Aggregate hours per grid cell for a cleaner density view
    # The data is already gridded by the GFW API, so just use lat/lon directly
    # Plot all vessel types with different colors
    type_config = {
        "FISHING":        {"color": "#e8590c", "zorder": 6, "label": "Fishing"},
        "CARGO":          {"color": "#1d4ed8", "zorder": 3, "label": "Cargo"},
        "PASSENGER":      {"color": "#16a34a", "zorder": 4, "label": "Passenger"},
        "CARRIER":        {"color": "#9333ea", "zorder": 5, "label": "Carrier"},
        "SEISMIC_VESSEL": {"color": "#dc2626", "zorder": 5, "label": "Seismic"},
        "BUNKER":         {"color": "#000000", "zorder": 5, "label": "Bunker"},
        "GEAR":           {"color": "#0891b2", "zorder": 5, "label": "Gear"},
        "OTHER":          {"color": "#6b7280", "zorder": 2, "label": "Other"},
    }

    for vtype in ["OTHER", "CARGO", "PASSENGER", "CARRIER", "SEISMIC_VESSEL", "BUNKER", "GEAR", "FISHING"]:
        subset = df[df["vessel_type"] == vtype]
        if subset.empty:
            continue
        cfg = type_config.get(vtype, {"color": "#6b7280", "zorder": 2, "label": vtype})

        # Size by log(hours) so high-activity cells stand out
        sizes = np.clip(np.log1p(subset["hours"]) * 3, 4, 50)

        ax.scatter(
            subset["lon"], subset["lat"],
            s=sizes,
            c=cfg["color"],
            alpha=0.5,
            edgecolors="none",
            transform=ccrs.PlateCarree(),
            zorder=cfg["zorder"],
            label=f"{cfg['label']} ({len(subset):,})",
            rasterized=True,
        )

    ax.legend(
        loc="upper left",
        fontsize=10,
        framealpha=0.9,
        markerscale=2,
        title="Vessel Type",
        title_fontsize=11,
    )

    ax.set_title(
        "Vessel Activity off Florida Coast — Jan–Mar 2026\nSource: Global Fishing Watch",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
