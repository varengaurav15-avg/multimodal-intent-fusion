"""The four gesture recognisers compared in the project.

All take the same input, a float tensor of shape (B, T, V, C) = (batch, 32, 21, 5) from
features.make_features, and return class logits of shape (B, num_classes). All are small
enough to run in a few milliseconds on a laptop CPU.

  cnn          1D-CNN over time (temporal convolutions with dilation)   - synopsis main model
  gru          bidirectional GRU with attention pooling                 - synopsis main model
  transformer  small Transformer encoder with a [CLS] token            - synopsis comparison [15]
  stgcn        spatio-temporal graph convolution on the hand skeleton   - synopsis comparison [19]

Every model splits into `backbone` (features) and `head` (final classifier). HaGRID
pretraining trains backbone + a HaGRID head; fine-tuning keeps the backbone and replaces
the head for our 9 classes.
"""
from __future__ import annotations

from typing import Dict, Type

import torch
from torch import nn

from canvas_app.learning.features import N_CHANNELS, N_JOINTS, T_FRAMES

# MediaPipe hand skeleton (same edges as HandLandmarksConnections.HAND_CONNECTIONS).
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


class GestureModel(nn.Module):
    """Common interface: forward(x) = head(backbone(x))."""

    feature_dim: int

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def backbone(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, V, C) -> (B, feature_dim)
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def replace_head(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))


# --------------------------------------------------------------------------- 1D-CNN
class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (k - 1) // 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.GELU(),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class CNN1D(GestureModel):
    def __init__(self, num_classes: int, width: int = 48, dropout: float = 0.2) -> None:
        super().__init__(num_classes)
        d_in = N_JOINTS * N_CHANNELS
        self.inp = nn.Sequential(nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.Sequential(
            TemporalBlock(width, width, 5, 1, dropout),
            TemporalBlock(width, width * 2, 5, 2, dropout),
            TemporalBlock(width * 2, width * 2, 3, 4, dropout),
        )
        self.feature_dim = width * 4  # mean + max pooling
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        b, t, v, c = x.shape
        h = self.inp(x.reshape(b, t, v * c)).transpose(1, 2)  # (B, width, T)
        h = self.blocks(h)
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)


# --------------------------------------------------------------------------- GRU
class GRUNet(GestureModel):
    def __init__(self, num_classes: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__(num_classes)
        d_in = N_JOINTS * N_CHANNELS
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.attn = nn.Linear(2 * hidden, 1)
        self.feature_dim = 2 * hidden
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        b, t, v, c = x.shape
        h, _ = self.gru(self.inp(x.reshape(b, t, v * c)))     # (B, T, 2H)
        w = torch.softmax(self.attn(h), dim=1)                 # attention over time
        return (w * h).sum(dim=1)


# --------------------------------------------------------------------------- Transformer
class TransformerNet(GestureModel):
    def __init__(self, num_classes: int, d_model: int = 64, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1) -> None:
        super().__init__(num_classes)
        d_in = N_JOINTS * N_CHANNELS
        self.inp = nn.Linear(d_in, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, T_FRAMES + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.feature_dim = d_model
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        b, t, v, c = x.shape
        h = self.inp(x.reshape(b, t, v * c))
        h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1) + self.pos[:, : t + 1]
        return self.norm(self.encoder(h)[:, 0])


# --------------------------------------------------------------------------- ST-GCN
def hand_adjacency() -> torch.Tensor:
    """Symmetric-normalised adjacency of the hand skeleton with self loops: D^-1/2 (A+I) D^-1/2."""
    a = torch.eye(N_JOINTS)
    for i, j in HAND_EDGES:
        a[i, j] = a[j, i] = 1.0
    d = a.sum(dim=1).pow(-0.5)
    return d[:, None] * a * d[None, :]


class STGCNBlock(nn.Module):
    """Graph conv over joints (with learnable edge importance) then temporal conv."""

    def __init__(self, c_in: int, c_out: int, stride: int, dropout: float) -> None:
        super().__init__()
        self.register_buffer("A", hand_adjacency())
        self.edge_importance = nn.Parameter(torch.ones(N_JOINTS, N_JOINTS))
        self.gcn = nn.Conv2d(c_in, c_out, 1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out), nn.GELU(), nn.Dropout(dropout),
            nn.Conv2d(c_out, c_out, (9, 1), stride=(stride, 1), padding=(4, 0)), nn.BatchNorm2d(c_out),
        )
        if c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=(stride, 1)), nn.BatchNorm2d(c_out))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T, V)
        a = self.A * self.edge_importance
        h = torch.einsum("bctv,vw->bctw", self.gcn(x), a)
        return self.act(self.tcn(h) + self.res(x))


class STGCN(GestureModel):
    def __init__(self, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__(num_classes)
        self.data_bn = nn.BatchNorm1d(N_CHANNELS * N_JOINTS)
        self.blocks = nn.Sequential(
            STGCNBlock(N_CHANNELS, 32, 1, dropout),
            STGCNBlock(32, 64, 2, dropout),
            STGCNBlock(64, 64, 1, dropout),
            STGCNBlock(64, 96, 2, dropout),
        )
        self.feature_dim = 96
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        b, t, v, c = x.shape
        h = self.data_bn(x.permute(0, 2, 3, 1).reshape(b, v * c, t))   # normalise per joint/channel
        h = h.reshape(b, v, c, t).permute(0, 2, 3, 1)                   # (B, C, T, V)
        h = self.blocks(h)
        return h.mean(dim=(2, 3))


MODELS: Dict[str, Type[GestureModel]] = {
    "cnn": CNN1D,
    "gru": GRUNet,
    "transformer": TransformerNet,
    "stgcn": STGCN,
}


def build_model(name: str, num_classes: int) -> GestureModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(MODELS)}")
    return MODELS[name](num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
