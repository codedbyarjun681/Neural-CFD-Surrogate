import torch
import torch.nn as nn
from models.encoder import PointNetEncoder
from models.trunk import SpatialTrunk
from models.positional_encoding import FourierPositionalEncoding


N_FIELDS = 6


class OutputHead(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = N_FIELDS, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionHead(nn.Module):
    def __init__(self, geom_dim: int, spatial_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(geom_dim + spatial_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, geom_emb: torch.Tensor, spatial_emb: torch.Tensor) -> torch.Tensor:
        geom_emb = geom_emb.expand(-1, spatial_emb.size(-2), -1)
        combined = torch.cat([geom_emb, spatial_emb], dim=-1)
        return self.net(combined)


class AeroSurrogate(nn.Module):
    def __init__(self, emb_dim: int = 512, n_fields: int = N_FIELDS, num_frequencies: int = 6, dropout: float = 0.15):
        super().__init__()
        self.encoder = PointNetEncoder(out_dim=emb_dim, dropout=dropout)
        self.pos_enc = FourierPositionalEncoding(num_frequencies=num_frequencies)
        self.trunk = SpatialTrunk(out_dim=emb_dim, input_dim=self.pos_enc.output_dim())
        self.fusion = FusionHead(geom_dim=emb_dim, spatial_dim=emb_dim, out_dim=emb_dim)
        self.head = OutputHead(in_dim=emb_dim, out_dim=n_fields, dropout=dropout)

    def forward(self, surface_pts: torch.Tensor, query_coords: torch.Tensor) -> torch.Tensor:
        geom_emb = self.encoder(surface_pts)
        if geom_emb.dim() == 1:
            geom_emb = geom_emb.unsqueeze(0)
        geom_emb = geom_emb.unsqueeze(-2)
        encoded_coords = self.pos_enc(query_coords)
        spatial_emb = self.trunk(encoded_coords)
        combined = self.fusion(geom_emb, spatial_emb)
        return self.head(combined)

    def encode(self, surface_pts: torch.Tensor) -> torch.Tensor:
        return self.encoder(surface_pts)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)