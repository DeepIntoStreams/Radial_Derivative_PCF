"""Second radial jet of a learned unitary or orthogonal development."""

import torch

from ._derivatives import DerivativeModel


class Jet2(DerivativeModel):
    """Return [U(lambda), dU/dlambda, (d^2U/dlambda^2)/2] per head."""

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.taylor_jets(paths, order=2), dim=1)
