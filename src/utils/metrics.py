"""Evaluation metrics for each task."""

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized haversine distance in kilometers."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


@torch.no_grad()
def evaluate_trajectory(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    scalers: dict | None = None,
) -> dict:
    """Trajectory prediction metrics: MSE, RMSE, MAE, and haversine error if scalers provided."""
    model.eval()
    all_preds, all_targets = [], []

    for sequences, targets in dataloader:
        preds = model(sequences.to(device)).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    mse = float(np.mean((preds - targets) ** 2))
    results = {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(preds - targets)))}

    if scalers and "delta_lat" in scalers and "delta_lon" in scalers:
        pred_lat = scalers["delta_lat"].inverse_transform(preds[:, :, 0].reshape(-1, 1)).flatten()
        pred_lon = scalers["delta_lon"].inverse_transform(preds[:, :, 1].reshape(-1, 1)).flatten()
        true_lat = scalers["delta_lat"].inverse_transform(targets[:, :, 0].reshape(-1, 1)).flatten()
        true_lon = scalers["delta_lon"].inverse_transform(targets[:, :, 1].reshape(-1, 1)).flatten()
        results["mean_haversine_km"] = float(np.mean(haversine_km(true_lat, true_lon, pred_lat, pred_lon)))

    return results


@torch.no_grad()
def evaluate_behavior(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: list[str] | None = None,
) -> dict:
    """Behavior classification metrics: accuracy, macro F1, per-class report."""
    model.eval()
    all_preds, all_labels = [], []

    for sequences, labels in dataloader:
        logits = model(sequences.to(device))
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    accuracy = float(np.mean(preds == labels))
    macro_f1 = float(f1_score(labels, preds, average="macro"))

    results = {"accuracy": accuracy, "macro_f1": macro_f1}

    if class_names:
        results["report"] = classification_report(labels, preds, target_names=class_names)

    return results


@torch.no_grad()
def evaluate_coordination(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    """Coordination detection metrics: accuracy, precision, recall, F1."""
    model.eval()
    all_preds, all_labels = [], []

    for track_a, track_b, labels in dataloader:
        logits = model(track_a.to(device), track_b.to(device))
        preds = (torch.sigmoid(logits) > 0.5).int().cpu().numpy().flatten()
        all_preds.append(preds)
        all_labels.append(labels.numpy().astype(int))

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": float(np.mean(preds == labels)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
