from __future__ import annotations

import torch
from torch import nn


class ConvAudioEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        mid = max(32, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(mid, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, C, F, T] -> [B, T, H]
        encoded = self.net(mel)
        pooled = encoded.mean(dim=2)
        return pooled.transpose(1, 2)


class BoundaryDetector(nn.Module):
    def __init__(
        self,
        mel_channels: int,
        engineered_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 4,
        num_transformer_layers: int = 4,
        num_attention_heads: int = 4,
        dropout: float = 0.15,
        architecture: str = "cnn_transformer_temporal_segmentation",
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.audio_encoder = ConvAudioEncoder(mel_channels, hidden_dim, dropout)
        self.engineered_encoder = nn.Sequential(
            nn.LayerNorm(engineered_dim),
            nn.Linear(engineered_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if architecture == "cnn_bigru_temporal_segmentation":
            self.temporal = nn.GRU(
                hidden_dim,
                hidden_dim // 2,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            temporal_dim = hidden_dim
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_attention_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, num_layers=num_transformer_layers)
            temporal_dim = hidden_dim

        self.frame_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, num_classes),
        )
        self.boundary_distance_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, 2),
            nn.Softplus(),
        )
        self.presence_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, 1),
        )
        self.center_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, 1),
            nn.Sigmoid(),
        )
        self.stem_change_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, mel: torch.Tensor, engineered: torch.Tensor) -> dict[str, torch.Tensor]:
        audio = self.audio_encoder(mel)
        engineered_features = self.engineered_encoder(engineered)
        fused = self.fusion(torch.cat([audio, engineered_features], dim=-1))

        if isinstance(self.temporal, nn.GRU):
            temporal, _ = self.temporal(fused)
        else:
            temporal = self.temporal(fused)

        frame_logits = self.frame_head(temporal)
        pooled = temporal.mean(dim=1)
        return {
            "frame_logits": frame_logits,
            "boundary_distances": self.boundary_distance_head(temporal),
            "presence_logits": self.presence_head(pooled).squeeze(-1),
            "center": self.center_head(pooled).squeeze(-1),
            "stem_change": self.stem_change_head(temporal).squeeze(-1),
        }


def build_model(
    mel_channels: int,
    engineered_dim: int,
    hidden_dim: int,
    num_transformer_layers: int,
    num_attention_heads: int,
    dropout: float,
    architecture: str,
    num_classes: int = 4,
) -> BoundaryDetector:
    return BoundaryDetector(
        mel_channels=mel_channels,
        engineered_dim=engineered_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_transformer_layers=num_transformer_layers,
        num_attention_heads=num_attention_heads,
        dropout=dropout,
        architecture=architecture,
    )

