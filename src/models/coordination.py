"""Multi-vessel coordination detector using shared LSTM encoder + pairwise attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinationDetector(nn.Module):
    """Detects coordinated movement between vessel pairs.

    Architecture:
        1. Shared LSTM encodes each vessel's track independently
        2. Multi-head cross-attention computes pairwise interaction features
        3. FC classifier outputs coordination probability
    """

    def __init__(
        self,
        input_size: int,
        vessel_hidden_size: int = 64,
        vessel_num_layers: int = 1,
        attention_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.vessel_encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=vessel_hidden_size,
            num_layers=vessel_num_layers,
            batch_first=True,
            dropout=dropout if vessel_num_layers > 1 else 0.0,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=vessel_hidden_size,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Classification head takes: [summary_a, summary_b, attended_a, attended_b]
        self.classifier = nn.Sequential(
            nn.Linear(vessel_hidden_size * 4, vessel_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(vessel_hidden_size, 1),
        )

    def encode_vessel(self, track: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single vessel's track.

        Returns:
            full_seq: (batch, seq_len, hidden) — full LSTM output for attention
            summary: (batch, hidden) — final hidden state as track summary
        """
        full_seq, _ = self.vessel_encoder(track)
        summary = full_seq[:, -1, :]
        return full_seq, summary

    def forward(self, track_a: torch.Tensor, track_b: torch.Tensor) -> torch.Tensor:
        """
        Args:
            track_a: (batch, seq_len, input_size) — vessel A features
            track_b: (batch, seq_len, input_size) — vessel B features

        Returns:
            (batch, 1) coordination probability (logit)
        """
        seq_a, summary_a = self.encode_vessel(track_a)
        seq_b, summary_b = self.encode_vessel(track_b)

        # Cross-attention: how does A attend to B and vice versa
        attended_a, _ = self.cross_attention(seq_a, seq_b, seq_b)
        attended_b, _ = self.cross_attention(seq_b, seq_a, seq_a)

        # Pool attended sequences to single vectors
        attended_a_pool = attended_a.mean(dim=1)
        attended_b_pool = attended_b.mean(dim=1)

        combined = torch.cat([summary_a, summary_b, attended_a_pool, attended_b_pool], dim=-1)
        return self.classifier(combined)
