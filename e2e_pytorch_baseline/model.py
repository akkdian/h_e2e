from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Backbone(nn.Module):
    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(inputs)
        return torch.flatten(features, start_dim=1)


class GRUTemporalHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 1,
        output_dim: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, sequence_features: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(sequence_features)
        last_hidden = hidden[-1]
        return self.regressor(last_hidden)


class EndToEndControlModel(nn.Module):
    def __init__(
        self,
        backbone_name: str = "resnet18",
        temporal_name: str = "gru",
        pretrained_backbone: bool = False,
        gru_hidden_dim: int = 256,
        gru_num_layers: int = 1,
        dropout: float = 0.0,
        output_dim: int = 2,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        if backbone_name != "resnet18":
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        if temporal_name != "gru":
            raise ValueError(f"Unsupported temporal module: {temporal_name}")

        self.backbone = ResNet18Backbone(pretrained=pretrained_backbone)
        self.temporal_head = GRUTemporalHead(
            input_dim=self.backbone.feature_dim,
            hidden_dim=gru_hidden_dim,
            num_layers=gru_num_layers,
            output_dim=output_dim,
            dropout=dropout,
        )

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, channels, height, width = inputs.shape
        flattened_inputs = inputs.view(batch_size * sequence_length, channels, height, width)
        frame_features = self.backbone(flattened_inputs)
        sequence_features = frame_features.view(batch_size, sequence_length, -1)
        return self.temporal_head(sequence_features)
