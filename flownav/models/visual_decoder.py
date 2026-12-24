"""Pool the navigation memory into one token and predict future RGB from it."""

import torch
from torch import nn


class VisualTokenizer(nn.Module):
    """[B, N, D] -> [B, 1, D]. The flow model still uses all N tokens."""

    def __init__(self, dim: int = 384, num_heads: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, memory_tokens: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(memory_tokens.size(0), -1, -1)
        pooled, _ = self.attention(query, memory_tokens, memory_tokens, need_weights=False)
        return self.norm(pooled + self.ffn(pooled))


class _RGBUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Only change CUDA storage layout, keeping NCHW dimensions and interpolation.
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        return super().forward(x)


def _upsample(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        _RGBUpsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class FutureRGBDecoder(nn.Module):
    """Predict [B, horizon, 3, 64, 64] from the visual token alone."""

    image_size = (64, 64)

    def __init__(self, horizon: int, dim: int = 384, num_heads: int = 8):
        super().__init__()
        # Entry i predicts the frame at waypoint i + 1, relative to the observation.
        self.time_embedding = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.temporal_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=4 * dim,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=2,
        )
        self.rgb_decoder = nn.Sequential(
            nn.Linear(dim, 256 * 4 * 4),
            nn.GELU(),
            nn.Unflatten(1, (256, 4, 4)),
            _upsample(256, 128),
            _upsample(128, 64),
            _upsample(64, 32),
            _upsample(32, 16),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, visual_token: torch.Tensor) -> torch.Tensor:
        if visual_token.ndim != 3 or visual_token.size(1) != 1:
            raise ValueError("Expected one visual token per sample [B, 1, D]")
        steps = self.temporal_encoder(visual_token + self.time_embedding)
        # All future steps share the same spatial decoder.
        rgb = self.rgb_decoder(steps.flatten(0, 1))
        return rgb.unflatten(0, steps.shape[:2])
