"""Shared training loop with early stopping, LR scheduling, and TensorBoard logging."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        config: dict,
        device: torch.device,
        log_dir: str = "runs",
        task: str = "trajectory",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.device = device
        self.task = task

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

        sched_cfg = config["scheduler"]
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            factor=sched_cfg["factor"],
            patience=sched_cfg["patience"],
        )

        self.grad_clip = config["gradient_clip"]
        self.patience = config["patience"]
        self.max_epochs = config["max_epochs"]
        self.writer = SummaryWriter(f"{log_dir}/{task}")

    def _forward_step(self, batch):
        """Unpack batch and compute loss. Handles different dataset formats."""
        if self.task == "coordination":
            track_a, track_b, labels = batch
            track_a = track_a.to(self.device)
            track_b = track_b.to(self.device)
            labels = labels.to(self.device).unsqueeze(-1)
            preds = self.model(track_a, track_b)
            return self.criterion(preds, labels), track_a.size(0)
        else:
            sequences, targets = batch
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            preds = self.model(sequences)
            return self.criterion(preds, targets), sequences.size(0)

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in self.train_loader:
            self.optimizer.zero_grad()
            loss, batch_size = self._forward_step(batch)
            loss.backward()

            if self.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        return total_loss / total_samples

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        for batch in self.val_loader:
            loss, batch_size = self._forward_step(batch)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        return total_loss / total_samples

    def fit(self) -> dict:
        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_state = None

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            self.scheduler.step(val_loss)

            lr = self.optimizer.param_groups[0]["lr"]
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("LR", lr, epoch)

            tqdm.write(
                f"[{self.task}] Epoch {epoch:3d} | train: {train_loss:.6f} | "
                f"val: {val_loss:.6f} | lr: {lr:.2e}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    tqdm.write(f"[{self.task}] Early stopping at epoch {epoch}")
                    break

        self.writer.close()
        if best_state:
            self.model.load_state_dict(best_state)
        return {"best_val_loss": best_val_loss, "epochs_trained": epoch}
