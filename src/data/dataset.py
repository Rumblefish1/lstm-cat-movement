"""PyTorch Datasets for each task: trajectory prediction, behavior classification,
and coordination detection."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Trajectory prediction
# ---------------------------------------------------------------------------

class TrajectoryDataset(Dataset):
    """Sliding-window dataset for single-vessel trajectory prediction.

    Each sample: (seq_len, n_features) -> (pred_horizon, 2) future displacements.
    """

    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.targets[idx]


def build_trajectory_sequences(
    tracks: pd.DataFrame,
    feature_cols: list[str],
    seq_length: int,
    pred_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding-window sequences for trajectory prediction."""
    all_seqs, all_targets = [], []
    for _, track in tracks.groupby("mmsi"):
        track = track.sort_values("timestamp")
        features = track[feature_cols].values
        displacements = track[["delta_lat", "delta_lon"]].values

        total = seq_length + pred_horizon
        for i in range(len(track) - total + 1):
            all_seqs.append(features[i : i + seq_length])
            all_targets.append(displacements[i + seq_length : i + total])

    return np.array(all_seqs), np.array(all_targets)


# ---------------------------------------------------------------------------
# Behavior classification
# ---------------------------------------------------------------------------

class BehaviorDataset(Dataset):
    """Sliding-window dataset for behavior classification.

    Each sample: (seq_len, n_features) -> int class label.
    """

    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]


def build_behavior_sequences(
    tracks: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    seq_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sequences for behavior classification.

    The label for each window is the majority class within that window.
    """
    all_seqs, all_labels = [], []
    for _, track in tracks.groupby("mmsi"):
        track = track.sort_values("timestamp")
        features = track[feature_cols].values
        labels = track[label_col].values

        for i in range(len(track) - seq_length + 1):
            all_seqs.append(features[i : i + seq_length])
            # Majority vote for the window label
            window_labels = labels[i : i + seq_length]
            values, counts = np.unique(window_labels, return_counts=True)
            all_labels.append(values[np.argmax(counts)])

    return np.array(all_seqs), np.array(all_labels)


# ---------------------------------------------------------------------------
# Coordination detection
# ---------------------------------------------------------------------------

class CoordinationDataset(Dataset):
    """Dataset of vessel-pair track segments for coordination scoring.

    Each sample: (track_a, track_b, label) where tracks are (overlap_len, n_features)
    and label is 1 (coordinated) or 0 (independent).
    """

    def __init__(
        self,
        tracks_a: list[np.ndarray],
        tracks_b: list[np.ndarray],
        labels: np.ndarray,
    ):
        self.tracks_a = [torch.FloatTensor(t) for t in tracks_a]
        self.tracks_b = [torch.FloatTensor(t) for t in tracks_b]
        self.labels = torch.FloatTensor(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.tracks_a[idx], self.tracks_b[idx], self.labels[idx]


def build_coordination_pairs(
    tracks: pd.DataFrame,
    feature_cols: list[str],
    proximity_threshold_km: float,
    min_overlap_steps: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Build vessel-pair samples for coordination detection.

    Pairs vessels whose tracks overlap temporally and come within
    proximity_threshold_km at any point. Labels must be supplied externally
    (e.g., from domain-expert annotation or rule-based heuristics).

    Returns placeholder structure — labeling logic to be implemented
    based on available ground truth.
    """
    from src.data.features import haversine_km

    tracks_a, tracks_b, labels = [], [], []
    vessels = tracks.groupby("mmsi")
    vessel_ids = list(vessels.groups.keys())

    for i, id_a in enumerate(vessel_ids):
        track_a = vessels.get_group(id_a).sort_values("timestamp")
        for id_b in vessel_ids[i + 1 :]:
            track_b = vessels.get_group(id_b).sort_values("timestamp")

            # Find temporal overlap
            t_start = max(track_a["timestamp"].min(), track_b["timestamp"].min())
            t_end = min(track_a["timestamp"].max(), track_b["timestamp"].max())
            if t_start >= t_end:
                continue

            seg_a = track_a[(track_a["timestamp"] >= t_start) & (track_a["timestamp"] <= t_end)]
            seg_b = track_b[(track_b["timestamp"] >= t_start) & (track_b["timestamp"] <= t_end)]

            # Resample to common timestamps via nearest-match
            common_times = sorted(set(seg_a["timestamp"]) & set(seg_b["timestamp"]))
            if len(common_times) < min_overlap_steps:
                continue

            seg_a = seg_a[seg_a["timestamp"].isin(common_times)]
            seg_b = seg_b[seg_b["timestamp"].isin(common_times)]

            # Proximity check
            dists = haversine_km(
                seg_a["latitude"].values, seg_a["longitude"].values,
                seg_b["latitude"].values, seg_b["longitude"].values,
            )
            if np.min(dists) > proximity_threshold_km:
                continue

            tracks_a.append(seg_a[feature_cols].values)
            tracks_b.append(seg_b[feature_cols].values)
            # TODO: Replace with actual labels (annotation or heuristic)
            labels.append(0)

    return tracks_a, tracks_b, np.array(labels)
