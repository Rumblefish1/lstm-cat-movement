"""Florida Vessel Movement Dashboard — Streamlit app.

Launch with:
    streamlit run dashboard.py
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Florida Vessel Movement",
    page_icon="🚢",
    layout="wide",
)

# ── Data loading ─────────────────────────────────────────────────────────────


def safe_parse(val):
    """Parse a stringified dict/list from CSV."""
    if pd.isna(val):
        return {}
    try:
        return ast.literal_eval(str(val))
    except (ValueError, SyntaxError):
        return {}


@st.cache_data
def load_presence():
    df = pd.read_csv(DATA_DIR / "gfw_vessel_presence.csv")
    df["month"] = pd.to_datetime(df["date"], format="%Y-%m")
    return df


@st.cache_data
def load_fishing():
    df = pd.read_csv(DATA_DIR / "gfw_fishing_events.csv")
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df["end"] = pd.to_datetime(df["end"], utc=True)

    pos = df["position"].apply(safe_parse)
    df["lat"] = pos.apply(lambda p: p.get("lat"))
    df["lon"] = pos.apply(lambda p: p.get("lon"))

    v = df["vessel"].apply(safe_parse)
    df["vessel_name"] = v.apply(lambda x: x.get("name", "Unknown"))
    df["vessel_ssvid"] = v.apply(lambda x: x.get("ssvid", ""))
    df["vessel_flag"] = v.apply(lambda x: x.get("flag", ""))
    df["vessel_gfw_id"] = v.apply(lambda x: x.get("id", ""))

    f = df["fishing"].apply(safe_parse)
    df["speed_knots"] = f.apply(lambda x: x.get("average_speed_knots"))
    df["distance_km"] = f.apply(lambda x: x.get("total_distance_km"))

    d = df["distances"].apply(safe_parse)
    df["shore_km"] = d.apply(lambda x: x.get("start_distance_from_shore_km"))
    df["port_km"] = d.apply(lambda x: x.get("start_distance_from_port_km"))

    df["duration_h"] = (df["end"] - df["start"]).dt.total_seconds() / 3600
    df["date_only"] = df["start"].dt.date
    return df


@st.cache_data
def load_encounters():
    df = pd.read_csv(DATA_DIR / "gfw_encounter_events.csv")
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df["end"] = pd.to_datetime(df["end"], utc=True)

    pos = df["position"].apply(safe_parse)
    df["lat"] = pos.apply(lambda p: p.get("lat"))
    df["lon"] = pos.apply(lambda p: p.get("lon"))

    v = df["vessel"].apply(safe_parse)
    df["vessel_name"] = v.apply(lambda x: x.get("name", "Unknown"))
    df["vessel_ssvid"] = v.apply(lambda x: x.get("ssvid", ""))
    df["vessel_flag"] = v.apply(lambda x: x.get("flag", ""))

    enc = df["encounter"].apply(safe_parse)
    df["encountered_vessel"] = enc.apply(lambda x: x.get("vessel", {}).get("name", "Unknown"))
    df["encounter_type"] = enc.apply(lambda x: x.get("type", ""))
    df["median_dist_km"] = enc.apply(lambda x: x.get("median_distance_kilometers"))
    df["median_speed_kn"] = enc.apply(lambda x: x.get("median_speed_knots"))

    df["duration_h"] = (df["end"] - df["start"]).dt.total_seconds() / 3600
    return df


presence = load_presence()
fishing = load_fishing()
encounters = load_encounters()

# ── Sidebar filters ──────────────────────────────────────────────────────────

st.sidebar.title("Filters")

# Date range
min_date = fishing["date_only"].min()
max_date = fishing["date_only"].max()
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if len(date_range) == 2:
    d_start, d_end = date_range
else:
    d_start, d_end = min_date, max_date

# Vessel type (presence)
vessel_types = sorted(presence["vessel_type"].dropna().unique())
selected_types = st.sidebar.multiselect(
    "Vessel types (presence map)",
    vessel_types,
    default=vessel_types,
)

# Flag filter (fishing events)
flags = sorted(fishing["vessel_flag"].dropna().unique())
selected_flags = st.sidebar.multiselect(
    "Flag state (fishing events)",
    flags,
    default=flags,
)

# Speed filter
max_speed = float(fishing["speed_knots"].dropna().max()) if not fishing["speed_knots"].dropna().empty else 20.0
speed_range = st.sidebar.slider(
    "Fishing speed (knots)",
    0.0, max_speed, (0.0, max_speed), step=0.5,
)

# Apply filters
f_fishing = fishing[
    (fishing["date_only"] >= d_start)
    & (fishing["date_only"] <= d_end)
    & (fishing["vessel_flag"].isin(selected_flags))
    & (fishing["speed_knots"].between(speed_range[0], speed_range[1]) | fishing["speed_knots"].isna())
]
f_presence = presence[presence["vessel_type"].isin(selected_types)]
f_encounters = encounters[
    (encounters["start"].dt.date >= d_start)
    & (encounters["start"].dt.date <= d_end)
]

# ── Header ───────────────────────────────────────────────────────────────────

st.title("Florida Vessel Movement Dashboard")
st.caption("Source: Global Fishing Watch API · Jan–Mar 2026")

# KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Vessels (presence)", f"{f_presence['vessel_id'].nunique():,}")
col2.metric("Fishing events", f"{len(f_fishing):,}")
col3.metric("Unique fishing vessels", f"{f_fishing['vessel_gfw_id'].nunique():,}")
col4.metric("Encounters", f"{len(f_encounters):,}")

# ── Tab layout ───────────────────────────────────────────────────────────────

tab_map, tab_fishing, tab_encounters, tab_timeline, tab_data = st.tabs(
    ["Vessel Map", "Fishing Activity", "Encounters", "Timeline", "Raw Data"]
)

# ── Tab 1: Vessel presence map ───────────────────────────────────────────────

with tab_map:
    st.subheader("Vessel Presence Heatmap")

    TYPE_COLORS = {
        "FISHING": [232, 89, 12],
        "CARGO": [29, 78, 216],
        "PASSENGER": [22, 163, 74],
        "OTHER": [107, 114, 128],
        "CARRIER": [147, 51, 234],
        "SEISMIC_VESSEL": [220, 38, 38],
        "BUNKER": [30, 30, 30],
        "GEAR": [8, 145, 178],
    }

    map_data = f_presence[["lat", "lon", "hours", "vessel_type", "ship_name", "flag"]].dropna(subset=["lat", "lon"]).copy()
    map_data["color"] = map_data["vessel_type"].map(TYPE_COLORS).apply(lambda c: c if isinstance(c, list) else [107, 114, 128])
    map_data["radius"] = np.clip(np.log1p(map_data["hours"]) * 800, 500, 8000)

    st.pydeck_chart(pdk.Deck(
        initial_view_state=pdk.ViewState(
            latitude=27.5, longitude=-83.0, zoom=5.5, pitch=0,
        ),
        layers=[
            pdk.Layer(
                "HeatmapLayer",
                data=map_data,
                get_position=["lon", "lat"],
                get_weight="hours",
                radius_pixels=15,
                intensity=1,
                threshold=0.1,
                opacity=0.7,
            ),
        ],
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    ), use_container_width=True)

    # Type breakdown
    st.subheader("Vessel Type Breakdown")
    type_counts = f_presence.groupby("vessel_type")["vessel_id"].nunique().sort_values(ascending=True)
    st.bar_chart(type_counts)

# ── Tab 2: Fishing activity ──────────────────────────────────────────────────

with tab_fishing:
    st.subheader("Fishing Events Map")
    st.caption(f"Showing {len(f_fishing):,} events")

    fish_map = f_fishing[["lat", "lon", "vessel_name", "vessel_flag", "speed_knots", "distance_km", "duration_h", "shore_km"]].dropna(subset=["lat", "lon"]).copy()
    fish_map["speed_knots"] = fish_map["speed_knots"].fillna(0)
    fish_map["radius"] = np.clip(fish_map["duration_h"] * 300, 300, 5000)

    # Color by speed: slow=yellow, fast=red
    fish_map["color_r"] = np.clip((fish_map["speed_knots"] / 5.0 * 255), 50, 255).astype(int)
    fish_map["color_g"] = np.clip(255 - (fish_map["speed_knots"] / 5.0 * 200), 30, 255).astype(int)
    fish_map["color_b"] = 30

    st.pydeck_chart(pdk.Deck(
        initial_view_state=pdk.ViewState(
            latitude=27.0, longitude=-83.5, zoom=6, pitch=30,
        ),
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                data=fish_map,
                get_position=["lon", "lat"],
                get_radius="radius",
                get_fill_color=["color_r", "color_g", "color_b", 180],
                pickable=True,
                auto_highlight=True,
            ),
        ],
        tooltip={
            "html": "<b>{vessel_name}</b> ({vessel_flag})<br>"
                    "Speed: {speed_knots:.1f} kn<br>"
                    "Distance: {distance_km:.1f} km<br>"
                    "Duration: {duration_h:.1f} h<br>"
                    "Shore: {shore_km:.0f} km",
            "style": {"backgroundColor": "#1a1a2e", "color": "white"},
        },
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    ), use_container_width=True)

    # Top vessels by event count
    st.subheader("Most Active Fishing Vessels")
    top_vessels = (
        f_fishing.groupby(["vessel_name", "vessel_flag"])
        .agg(events=("id", "count"), total_distance_km=("distance_km", "sum"), avg_speed=("speed_knots", "mean"))
        .sort_values("events", ascending=False)
        .head(20)
        .reset_index()
    )
    top_vessels["total_distance_km"] = top_vessels["total_distance_km"].round(1)
    top_vessels["avg_speed"] = top_vessels["avg_speed"].round(2)
    st.dataframe(top_vessels, use_container_width=True, hide_index=True)

# ── Tab 3: Encounters ────────────────────────────────────────────────────────

with tab_encounters:
    st.subheader("Vessel Encounters")
    st.caption(f"{len(f_encounters)} encounter events — vessel pairs meeting at sea")

    if f_encounters.empty:
        st.info("No encounters in the selected date range.")
    else:
        enc_map = f_encounters[["lat", "lon", "vessel_name", "encountered_vessel", "encounter_type", "median_dist_km", "median_speed_kn", "duration_h"]].dropna(subset=["lat", "lon"]).copy()

        st.pydeck_chart(pdk.Deck(
            initial_view_state=pdk.ViewState(
                latitude=enc_map["lat"].mean(), longitude=enc_map["lon"].mean(), zoom=7, pitch=0,
            ),
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=enc_map,
                    get_position=["lon", "lat"],
                    get_radius=3000,
                    get_fill_color=[255, 50, 50, 200],
                    pickable=True,
                ),
                # Pulsing ring around encounters
                pdk.Layer(
                    "ScatterplotLayer",
                    data=enc_map,
                    get_position=["lon", "lat"],
                    get_radius=8000,
                    get_fill_color=[255, 50, 50, 40],
                    stroked=True,
                    get_line_color=[255, 80, 80, 150],
                    line_width_min_pixels=2,
                ),
            ],
            tooltip={
                "html": "<b>{vessel_name}</b> met <b>{encountered_vessel}</b><br>"
                        "Type: {encounter_type}<br>"
                        "Median distance: {median_dist_km:.3f} km<br>"
                        "Median speed: {median_speed_kn:.3f} kn<br>"
                        "Duration: {duration_h:.1f} h",
                "style": {"backgroundColor": "#1a1a2e", "color": "white"},
            },
            map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        ), use_container_width=True)

        # Encounter detail table
        st.subheader("Encounter Details")
        enc_table = f_encounters[["start", "vessel_name", "vessel_flag", "encountered_vessel", "encounter_type", "median_dist_km", "duration_h"]].copy()
        enc_table["start"] = enc_table["start"].dt.strftime("%Y-%m-%d %H:%M")
        enc_table["median_dist_km"] = enc_table["median_dist_km"].round(3)
        enc_table["duration_h"] = enc_table["duration_h"].round(1)
        enc_table.columns = ["Time", "Vessel A", "Flag", "Vessel B", "Type", "Distance (km)", "Duration (h)"]
        st.dataframe(enc_table, use_container_width=True, hide_index=True)

# ── Tab 4: Timeline ──────────────────────────────────────────────────────────

with tab_timeline:
    st.subheader("Fishing Activity Over Time")

    daily = f_fishing.groupby("date_only").agg(
        events=("id", "count"),
        vessels=("vessel_gfw_id", "nunique"),
        total_distance=("distance_km", "sum"),
    ).reset_index()
    daily.columns = ["Date", "Events", "Unique Vessels", "Total Distance (km)"]
    daily = daily.set_index("Date")

    st.line_chart(daily[["Events", "Unique Vessels"]])

    st.subheader("Daily Fishing Distance (km)")
    st.area_chart(daily[["Total Distance (km)"]])

    # Vessel-level timeline
    st.subheader("Individual Vessel Timeline")
    vessel_names = sorted(f_fishing["vessel_name"].dropna().unique())
    selected_vessel = st.selectbox("Select vessel", vessel_names)

    if selected_vessel:
        v_data = f_fishing[f_fishing["vessel_name"] == selected_vessel].sort_values("start")
        st.caption(f"{len(v_data)} events · Flag: {v_data['vessel_flag'].iloc[0]}")

        v_timeline = v_data[["start", "speed_knots", "distance_km", "shore_km", "duration_h"]].copy()
        v_timeline["start"] = v_timeline["start"].dt.tz_localize(None)
        v_timeline = v_timeline.set_index("start")
        st.line_chart(v_timeline[["speed_knots", "distance_km"]])

        # Show that vessel's events on a map
        v_map = v_data[["lat", "lon", "speed_knots", "duration_h"]].dropna(subset=["lat", "lon"]).copy()
        v_map["order"] = range(len(v_map))
        v_map["color_r"] = np.clip((v_map["order"] / max(len(v_map) - 1, 1) * 255), 0, 255).astype(int)
        v_map["color_g"] = 100
        v_map["color_b"] = np.clip(255 - (v_map["order"] / max(len(v_map) - 1, 1) * 255), 0, 255).astype(int)

        st.pydeck_chart(pdk.Deck(
            initial_view_state=pdk.ViewState(
                latitude=v_map["lat"].mean(),
                longitude=v_map["lon"].mean(),
                zoom=7,
            ),
            layers=[
                # Lines connecting sequential events
                pdk.Layer(
                    "LineLayer",
                    data=pd.DataFrame({
                        "start": list(zip(v_map["lon"].iloc[:-1], v_map["lat"].iloc[:-1])),
                        "end": list(zip(v_map["lon"].iloc[1:], v_map["lat"].iloc[1:])),
                    }),
                    get_source_position="start",
                    get_target_position="end",
                    get_color=[255, 200, 50, 150],
                    get_width=2,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=v_map,
                    get_position=["lon", "lat"],
                    get_radius=1500,
                    get_fill_color=["color_r", "color_g", "color_b", 200],
                    pickable=True,
                ),
            ],
            tooltip={
                "html": "Speed: {speed_knots:.1f} kn<br>Duration: {duration_h:.1f} h",
                "style": {"backgroundColor": "#1a1a2e", "color": "white"},
            },
            map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        ), use_container_width=True)

# ── Tab 5: Raw data ──────────────────────────────────────────────────────────

with tab_data:
    st.subheader("Raw Data Explorer")

    dataset = st.radio("Dataset", ["Fishing Events", "Encounter Events", "Vessel Presence"], horizontal=True)

    if dataset == "Fishing Events":
        show = f_fishing[["start", "vessel_name", "vessel_flag", "lat", "lon", "speed_knots", "distance_km", "duration_h", "shore_km", "port_km"]].copy()
        show["start"] = show["start"].dt.strftime("%Y-%m-%d %H:%M")
    elif dataset == "Encounter Events":
        show = f_encounters[["start", "vessel_name", "encountered_vessel", "encounter_type", "lat", "lon", "median_dist_km", "duration_h"]].copy()
        show["start"] = show["start"].dt.strftime("%Y-%m-%d %H:%M")
    else:
        show = f_presence[["date", "ship_name", "vessel_type", "flag", "lat", "lon", "hours", "mmsi"]].copy()

    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button(
        "Download as CSV",
        show.to_csv(index=False),
        f"{dataset.lower().replace(' ', '_')}.csv",
        "text/csv",
    )
