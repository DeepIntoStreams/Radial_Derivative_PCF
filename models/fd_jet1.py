"""Centered finite-difference approximation to the first radial jet."""

import math

import torch

from ._derivatives import DerivativeModel


class FDJet1(DerivativeModel):
    """Return the development and its centered radial finite difference."""

    def __init__(
        self,
        input_size: int,
        matrix_size: int = 5,
        heads: int = 8,
        group: str = "unitary",
        finite_difference_step: float = 0.1,
        normalize_directions: bool = False,
        bound_scales: bool = False,
    ) -> None:
        super().__init__(input_size, matrix_size, heads, group,
                         normalize_directions=normalize_directions,
                         bound_scales=bound_scales)
        if not math.isfinite(finite_difference_step) or finite_difference_step <= 0:
            raise ValueError("finite_difference_step must be finite and positive.")
        self.finite_difference_step = finite_difference_step

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        return self.finite_difference_blocks(paths, self.finite_difference_step)
