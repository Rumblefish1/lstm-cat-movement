"""LSTM model for predicting large cat movement trajectories."""

import torch
import torch.nn as nn


class CatMovementLSTM(nn.Module):
    """LSTM that predicts future displacement vectors from movement + covariate sequences.

    Architecture:
        Input -> LSTM layers -> FC head -> (pred_horizon, 2) displacements
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
        pred_horizon: int = 12,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.pred_horizon = pred_horizon

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size) input features

        Returns:
            (batch, pred_horizon, 2) predicted displacements
        """
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]  # Take final timestep
        out = self.fc(last_hidden)
        return out.view(-1, self.pred_horizon, 2)
