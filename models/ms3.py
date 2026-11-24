"""First three matrix-signature levels in a learned development frame."""

import torch

from ._derivatives import DerivativeModel


class MS3(DerivativeModel):
    """Return [D_1,D_2,D_3], with D_q=J_q U(lambda)* and J_q=U^(q)/q!."""

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        return self.signature_blocks(paths, depth=3)
