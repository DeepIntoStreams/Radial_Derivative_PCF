"""First radial jet of a learned unitary or orthogonal development."""

import torch

from ._derivatives import DerivativeModel


class Jet1(DerivativeModel):
    """Return [U(lambda), dU/dlambda] for each learned radial head."""

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.taylor_jets(paths, order=1), dim=1)
