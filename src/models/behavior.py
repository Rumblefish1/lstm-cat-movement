"""LSTM classifier for boat behavior/activity type."""

import torch
import torch.nn as nn


class BehaviorLSTM(nn.Module):
    """Bidirectional LSTM that classifies a movement window into a behavior
    category (anchored, cruising, fishing, tourism, transit, drifting)."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.4,
        bidirectional: bool = True,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(lstm_out_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            (batch, num_classes) raw logits
        """
        lstm_out, _ = self.lstm(x)
        # Use final timestep (for bidirectional, this captures both directions)
        out = self.fc(lstm_out[:, -1, :])
        return out
