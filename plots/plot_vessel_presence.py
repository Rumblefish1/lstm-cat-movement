"""Plot vessel presence data from GFW for the Florida coast.

Produces:
  plots/vessel_positions_map.png    — spatial map of all vessel positions, colored by vessel type
  plots/vessel_activity_timeseries.png — monthly vessel activity (unique vessels + total hours)

Usage:
    python plots/plot_vessel_presence.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

INPUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "gfw_vessel_presence.csv"
OUTPUT_DIR = Path(__file__).resolve().parent

# Florida coastline outline (simplified) for visual context
# Key points tracing the coast roughly: Key West → Miami → Cape Canaveral → Jacksonville → Pensacola
FLORIDA_COAST_LAT = [24.55, 25.76, 26.19, 27.34, 28.04, 28.41, 29.21, 30.33, 30.41, 30.21, 29.76, 30.28, 30.40]
FLORIDA_COAST_LON = [-81.78, -80.19, -80.10, -80.23, -80.10, -80.60, -81.03, -81.43, -82.60, -84.30, -85.35, -86.53, -87.37]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT)
    # Parse 'date' as period start (format is "YYYY-MM")
    df["month"] = pd.to_datetime(df["date"], format="%Y-%m")
    return df


def plot_vessel_map(df: pd.DataFrame) -> None:
    """Spatial scatter of vessel positions, colored by vessel type."""
    fig, ax = plt.subplots(figsize=(14, 10))

    type_order = df["vessel_type"].value_counts().index.tolist()
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(type_order), 8)))
    type_colors = {vt: colors[i] for i, vt in enumerate(type_order)}

    # Plot each type, smallest count first so rarer types aren't hidden
    for vtype in reversed(type_order):
        subset = df[df["vessel_type"] == vtype]
        ax.scatter(
            subset["lon"],
            subset["lat"],
            c=[type_colors[vtype]],
            s=0.5,
            alpha=0.3,
            label=f"{vtype} ({len(subset):,})",
            rasterized=True,
        )

    # Florida coastline reference
    ax.plot(FLORIDA_COAST_LON, FLORIDA_COAST_LAT, "k-", linewidth=1.5, alpha=0.6, label="FL coast (approx)")

    ax.set_xlim(-88, -79)
    ax.set_ylim(24, 31.5)
    ax.set_xlabel("Longitude", fontsize=12)
    ax.set_ylabel("Latitude", fontsize=12)
    ax.set_title("Vessel Presence off Florida Coast — 2026 (GFW)", fontsize=14)
    ax.set_aspect("equal")

    legend = ax.legend(loc="upper left", fontsize=9, markerscale=10, framealpha=0.9)
    for handle in legend.legend_handles:
        handle.set_alpha(1)

    fig.tight_layout()
    out = OUTPUT_DIR / "vessel_positions_map.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_activity_timeseries(df: pd.DataFrame) -> None:
    """Monthly time series of unique vessels and total presence hours."""
    monthly = df.groupby("month").agg(
        unique_vessels=("vessel_id", "nunique"),
        total_hours=("hours", "sum"),
    ).sort_index()

    fig, ax1 = plt.subplots(figsize=(14, 5))

    color_vessels = "#2176AE"
    color_hours = "#E8553A"

    # Bar chart for unique vessels
    bar_width = 20  # days width for bars
    ax1.bar(
        monthly.index,
        monthly["unique_vessels"],
        width=bar_width,
        color=color_vessels,
        alpha=0.7,
        label="Unique vessels",
    )
    ax1.set_xlabel("Month", fontsize=12)
    ax1.set_ylabel("Unique Vessels", fontsize=12, color=color_vessels)
    ax1.tick_params(axis="y", labelcolor=color_vessels)

    # Line chart for total hours on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(
        monthly.index,
        monthly["total_hours"],
        color=color_hours,
        marker="o",
        linewidth=2,
        markersize=6,
        label="Total presence hours",
    )
    ax2.set_ylabel("Total Presence Hours", fontsize=12, color=color_hours)
    ax2.tick_params(axis="y", labelcolor=color_hours)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax1.set_title("Vessel Activity off Florida Coast — 2026 Monthly (GFW)", fontsize=14)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

    fig.tight_layout()
    out = OUTPUT_DIR / "vessel_activity_timeseries.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    print(f"Reading {INPUT} ...")
    df = load_data()
    print(f"  {len(df):,} rows, {df['vessel_id'].nunique():,} unique vessels, "
          f"{df['month'].nunique()} months")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_vessel_map(df)
    plot_activity_timeseries(df)
    print("Done.")


if __name__ == "__main__":
    main()
