import torch
import torch.nn as nn


class PointNetEncoder(nn.Module):
    def __init__(self, out_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.per_point_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        x = self.per_point_mlp(pts)
        max_pooled, _ = torch.max(x, dim=-2)
        mean_pooled = torch.mean(x, dim=-2)
        pooled = torch.cat([max_pooled, mean_pooled], dim=-1)
        return self.global_mlp(pooled)