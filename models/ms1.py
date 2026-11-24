"""First matrix-signature level in the frame of a learned development."""

import torch

from ._derivatives import DerivativeModel


class MS1(DerivativeModel):
    """Return D_1=J_1 U(lambda)*, where * denotes the adjoint."""

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        return self.signature_blocks(paths, depth=1)
