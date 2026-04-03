"""Custom loss functions for boat movement prediction."""

import numpy as np
import torch
import torch.nn as nn


class HaversineLoss(nn.Module):
    """Loss based on haversine (great-circle) distance between predicted and
    true displacement endpoints. Operates on cumulative displacements converted
    back to absolute lat/lon from a reference point."""

    def __init__(self, earth_radius_km: float = 6371.0):
        super().__init__()
        self.R = earth_radius_km

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (batch, horizon, 2) predicted (delta_lat, delta_lon) in degrees
            target: (batch, horizon, 2) true (delta_lat, delta_lon) in degrees

        Returns:
            Scalar mean haversine distance across batch and horizon.
        """
        # Cumulative sum to get relative positions from origin
        pred_cum = torch.cumsum(pred, dim=1)
        target_cum = torch.cumsum(target, dim=1)

        lat1 = torch.deg2rad(target_cum[..., 0])
        lon1 = torch.deg2rad(target_cum[..., 1])
        lat2 = torch.deg2rad(pred_cum[..., 0])
        lon2 = torch.deg2rad(pred_cum[..., 1])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
        dist_km = self.R * 2 * torch.asin(torch.sqrt(a.clamp(min=0, max=1)))

        return dist_km.mean()


class CosineCorrectedMSELoss(nn.Module):
    """MSE with cos(latitude) correction on the longitude term so that
    lat/lon errors are weighted proportionally to their real-world distance.

    Simpler and more stable than full haversine — recommended as a first step."""

    def __init__(self, reference_latitude_deg: float = 27.5):
        """
        Args:
            reference_latitude_deg: Central latitude of the study area.
                27.5 is roughly central Florida coast.
        """
        super().__init__()
        self.cos_factor = np.cos(np.radians(reference_latitude_deg))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (batch, horizon, 2) predicted (delta_lat, delta_lon)
            target: (batch, horizon, 2) true (delta_lat, delta_lon)
        """
        dlat = pred[..., 0] - target[..., 0]
        dlon = (pred[..., 1] - target[..., 1]) * self.cos_factor
        return (dlat ** 2 + dlon ** 2).mean()


def get_loss_fn(name: str, **kwargs) -> nn.Module:
    """Factory for trajectory loss functions."""
    losses = {
        "mse": nn.MSELoss,
        "haversine": HaversineLoss,
        "cosine_corrected_mse": CosineCorrectedMSELoss,
    }
    if name not in losses:
        raise ValueError(f"Unknown loss '{name}'. Choose from: {list(losses.keys())}")
    return losses[name](**kwargs)
