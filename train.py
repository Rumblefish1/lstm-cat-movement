"""Main training entrypoint. Supports all three tasks via --task flag."""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.data.preprocessing import preprocess_pipeline
from src.training.losses import get_loss_fn
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils import metrics as M


def make_splits(dataset, cfg):
    n = len(dataset)
    n_train = int(n * cfg["data"]["train_split"])
    n_val = int(n * cfg["data"]["val_split"])
    n_test = n - n_train - n_val
    return random_split(dataset, [n_train, n_val, n_test])


def train_trajectory(cfg, df, scalers, device):
    from src.data.dataset import TrajectoryDataset, build_trajectory_sequences
    from src.models.trajectory import TrajectoryLSTM

    feature_cols = cfg["features"]["kinematic"] + cfg["features"]["environmental"] + cfg["features"]["temporal"]
    actual_cols = [c for c in df.columns if c in feature_cols or c.startswith("lc_")]

    sequences, targets = build_trajectory_sequences(
        df, actual_cols, cfg["data"]["sequence_length"], cfg["data"]["prediction_horizon"]
    )

    dataset = TrajectoryDataset(sequences, targets)
    train_ds, val_ds, test_ds = make_splits(dataset, cfg)

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs)
    test_loader = DataLoader(test_ds, batch_size=bs)

    model = TrajectoryLSTM(
        input_size=sequences.shape[2],
        hidden_size=cfg["trajectory_model"]["hidden_size"],
        num_layers=cfg["trajectory_model"]["num_layers"],
        dropout=cfg["trajectory_model"]["dropout"],
        bidirectional=cfg["trajectory_model"]["bidirectional"],
        pred_horizon=cfg["data"]["prediction_horizon"],
    )

    loss_name = cfg["training"]["loss"]["trajectory"]
    criterion = get_loss_fn(loss_name)

    trainer = Trainer(model, train_loader, val_loader, criterion, cfg["training"], device, task="trajectory")
    result = trainer.fit()
    print(f"\nBest val loss: {result['best_val_loss']:.6f}")

    test_metrics = M.evaluate_trajectory(model, test_loader, device, scalers)
    print("Test metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.6f}")

    return model


def train_behavior(cfg, df, device):
    from src.data.dataset import BehaviorDataset, build_behavior_sequences
    from src.models.behavior import BehaviorLSTM

    feature_cols = cfg["features"]["kinematic"] + cfg["features"]["environmental"] + cfg["features"]["temporal"]
    actual_cols = [c for c in df.columns if c in feature_cols or c.startswith("lc_")]
    class_names = cfg["behavior"]["classes"]

    sequences, labels = build_behavior_sequences(df, actual_cols, "behavior", cfg["data"]["sequence_length"])

    dataset = BehaviorDataset(sequences, labels)
    train_ds, val_ds, test_ds = make_splits(dataset, cfg)

    # Compute class weights from training set
    train_labels = np.array([dataset.labels[i].item() for i in train_ds.indices])
    class_counts = np.bincount(train_labels, minlength=len(class_names)).astype(float)
    class_weights = torch.FloatTensor(1.0 / np.maximum(class_counts, 1)).to(device)
    class_weights /= class_weights.sum()

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs)
    test_loader = DataLoader(test_ds, batch_size=bs)

    model = BehaviorLSTM(
        input_size=sequences.shape[2],
        num_classes=len(class_names),
        hidden_size=cfg["behavior_model"]["hidden_size"],
        num_layers=cfg["behavior_model"]["num_layers"],
        dropout=cfg["behavior_model"]["dropout"],
        bidirectional=cfg["behavior_model"]["bidirectional"],
    )

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    trainer = Trainer(model, train_loader, val_loader, criterion, cfg["training"], device, task="behavior")
    result = trainer.fit()
    print(f"\nBest val loss: {result['best_val_loss']:.6f}")

    test_metrics = M.evaluate_behavior(model, test_loader, device, class_names)
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}, macro F1: {test_metrics['macro_f1']:.4f}")
    if "report" in test_metrics:
        print(test_metrics["report"])

    return model


def train_coordination(cfg, df, device):
    from src.data.dataset import CoordinationDataset, build_coordination_pairs
    from src.models.coordination import CoordinationDetector

    feature_cols = cfg["features"]["kinematic"] + cfg["features"]["environmental"] + cfg["features"]["temporal"]
    actual_cols = [c for c in df.columns if c in feature_cols or c.startswith("lc_")]
    coord_cfg = cfg["coordination_model"]

    tracks_a, tracks_b, labels = build_coordination_pairs(
        df, actual_cols, coord_cfg["proximity_threshold_km"], coord_cfg["min_overlap_steps"]
    )

    if len(labels) == 0:
        print("No vessel pairs found for coordination training. Skipping.")
        return None

    dataset = CoordinationDataset(tracks_a, tracks_b, labels)
    train_ds, val_ds, test_ds = make_splits(dataset, cfg)

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs)
    test_loader = DataLoader(test_ds, batch_size=bs)

    input_size = tracks_a[0].shape[1]
    model = CoordinationDetector(
        input_size=input_size,
        vessel_hidden_size=coord_cfg["vessel_hidden_size"],
        vessel_num_layers=coord_cfg["vessel_num_layers"],
        attention_heads=coord_cfg["attention_heads"],
        dropout=coord_cfg["dropout"],
    )

    criterion = torch.nn.BCEWithLogitsLoss()
    trainer = Trainer(model, train_loader, val_loader, criterion, cfg["training"], device, task="coordination")
    result = trainer.fit()
    print(f"\nBest val loss: {result['best_val_loss']:.6f}")

    test_metrics = M.evaluate_coordination(model, test_loader, device)
    print("Test metrics:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train boat movement models")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--task", choices=["trajectory", "behavior", "coordination", "all"], default="all")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg["training"]["seed"])

    ais_path = os.path.join(cfg["data"]["raw_dir"], cfg["data"]["ais_file"])
    cov_path = os.path.join(cfg["data"]["raw_dir"], cfg["data"]["covariates_file"])

    feature_cols = cfg["features"]["kinematic"] + cfg["features"]["environmental"] + cfg["features"]["temporal"]
    # Spatial features added by feature engineering, append if configured
    feature_cols += cfg["features"].get("spatial", [])

    df, scalers = preprocess_pipeline(
        ais_path, cov_path, feature_cols, cfg["data"].get("bounds"), cfg["data"]["min_track_length"]
    )

    print(f"Device: {device}")
    print(f"Tracks: {df['mmsi'].nunique()} vessels, {len(df)} total fixes")

    os.makedirs("checkpoints", exist_ok=True)
    tasks = ["trajectory", "behavior", "coordination"] if args.task == "all" else [args.task]

    for task in tasks:
        print(f"\n{'='*60}\nTraining: {task}\n{'='*60}")
        if task == "trajectory":
            model = train_trajectory(cfg, df, scalers, device)
        elif task == "behavior":
            model = train_behavior(cfg, df, device)
        elif task == "coordination":
            model = train_coordination(cfg, df, device)

        if model is not None:
            path = f"checkpoints/{task}_model.pt"
            torch.save({"model_state_dict": model.state_dict(), "config": cfg}, path)
            print(f"Saved to {path}")


if __name__ == "__main__":
    main()
