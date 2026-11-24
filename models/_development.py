"""Time-ordered development products shared by the original PCF baselines.

Adapted from DeepIntoStreams/UnitaryDevInversion under the MIT license.
See LICENSE and THIRD_PARTY_NOTICE.md for attribution.
"""

import torch
from torch import nn


def ordered_product(increments: torch.Tensor) -> torch.Tensor:
    """Multiply ``(N, time, heads, k, k)`` matrices in order using a balanced tree."""
    batch, _, heads, size, _ = increments.shape
    identity = torch.eye(size, device=increments.device, dtype=increments.dtype)
    identity = identity.reshape(1, 1, 1, size, size).expand(batch, 1, heads, -1, -1)
    if increments.shape[1] == 0:
        return identity[:, 0] + increments.sum()
    while increments.shape[1] > 1:
        if increments.shape[1] % 2 == 1:
            increments = torch.cat([increments, identity], dim=1)
        pairs = increments.shape[1] // 2
        increments = increments.reshape(batch * pairs, 2, heads, size, size)
        increments = torch.einsum("bcij,bcjk->bcik", increments[:, 0], increments[:, 1])
        increments = increments.reshape(batch, pairs, heads, size, size)
    return increments[:, 0]


class DevelopmentFeatureModel(nn.Module):
    """Convert already time-augmented paths into one block of matrix features.

    The environment supplies paths of shape ``(N, observations, input_size)``.
    The model prepends the origin; it does not add another time coordinate.
    Outputs have shape ``(N, 1, heads, matrix_size, matrix_size)``.
    """

    def __init__(self, projection: nn.Module):
        super().__init__()
        self.projection = projection
        self.input_size = projection.input_size
        self.matrix_size = projection.matrix_size
        self.heads = projection.heads

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        if paths.ndim != 3 or paths.shape[-1] != self.input_size:
            raise ValueError("paths must have shape (N, observations, input_size).")
        paths = paths.to(dtype=self.projection.A.dtype, device=self.projection.A.device)
        batch = paths.shape[0]
        origin = paths.new_zeros((batch, 1, self.input_size))
        vertices = torch.cat([origin, paths], dim=1)
        increments = vertices[:, 1:] - vertices[:, :-1]
        matrices = self.projection(increments.reshape(-1, self.input_size)).reshape(
            batch, increments.shape[1], self.heads, self.matrix_size, self.matrix_size
        )
        return ordered_product(matrices).unsqueeze(1)
