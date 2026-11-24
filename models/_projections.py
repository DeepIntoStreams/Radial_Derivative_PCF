"""Trainable Lie-algebra generators and stable matrix exponentials.

Adapted from DeepIntoStreams/UnitaryDevInversion under the MIT license.
See LICENSE and THIRD_PARTY_NOTICE.md for attribution.
"""

import torch
from torch import nn


def matrix_power_two_batch(matrices: torch.Tensor, powers: torch.Tensor) -> torch.Tensor:
    """Raise each square matrix to its corresponding integer power ``2**powers``."""
    if matrices.ndim < 2 or matrices.shape[-2] != matrices.shape[-1]:
        raise ValueError("matrices must contain square matrices.")
    powers = torch.as_tensor(powers, device=matrices.device)
    if powers.shape != matrices.shape[:-2]:
        raise ValueError("powers must match the batch dimensions of matrices.")
    if powers.is_floating_point() or powers.is_complex() or powers.dtype == torch.bool:
        raise ValueError("powers must contain nonnegative integers.")
    if powers.numel() == 0:
        return matrices
    if torch.any(powers < 0).item():
        raise ValueError("powers must contain nonnegative integers.")

    original_shape = matrices.shape
    matrices = matrices.reshape(-1, matrices.shape[-2], matrices.shape[-1])
    sorted_powers, order = torch.sort(powers.reshape(-1).long())
    values, counts = torch.unique_consecutive(sorted_powers, return_counts=True)
    pieces = []
    start = 0
    for exponent, count in zip(values.cpu().tolist(), counts.cpu().tolist()):
        indices = order[start : start + count]
        pieces.append(
            torch.linalg.matrix_power(matrices.index_select(0, indices), 1 << exponent)
        )
        start += count
    powered = torch.cat(pieces, dim=0)
    return torch.empty_like(matrices).index_copy(0, order, powered).reshape(original_shape)


def rescaled_matrix_exp(matrices: torch.Tensor) -> torch.Tensor:
    """Evaluate matrix exponentials by scaling and squaring each matrix."""
    if matrices.numel() == 0:
        return torch.linalg.matrix_exp(matrices)
    norms = torch.max(torch.sum(torch.abs(matrices), dim=-2), dim=-1).values
    powers = torch.ceil(torch.log2(norms.clamp_min(1))).long()
    scale = torch.pow(0.5, powers.to(norms.dtype))[..., None, None]
    return matrix_power_two_batch(torch.linalg.matrix_exp(scale * matrices), powers)


class _GeneratorBank(nn.Module):
    """Shared increment projection for independent trainable matrix maps."""

    def __init__(self, input_size, matrix_size, heads, *, dtype, restricted=False):
        super().__init__()
        if input_size < 1 or matrix_size < 1 or heads < 1:
            raise ValueError("input_size, matrix_size and heads must be positive.")
        self.input_size = input_size
        self.matrix_size = matrix_size
        self.heads = heads
        shape = (
            (input_size, heads, matrix_size - 1)
            if restricted
            else (input_size, heads, matrix_size, matrix_size)
        )
        self.A = nn.Parameter(torch.empty(shape, dtype=dtype))

    def _matrix_parameters(self):
        raise NotImplementedError

    def generators(self) -> torch.Tensor:
        """Return constrained generators with shape ``(heads, input_size, k, k)``."""
        return self._matrix_parameters().permute(1, 0, 2, 3)

    def project_increments(self, increments: torch.Tensor) -> torch.Tensor:
        """Map ``(N, input_size)`` increments to ``(N, heads, k, k)`` generators."""
        if increments.ndim != 2 or increments.shape[-1] != self.input_size:
            raise ValueError("increments must have shape (N, input_size).")
        increments = increments.to(dtype=self.A.dtype, device=self.A.device)
        matrices = self._matrix_parameters().permute(1, 2, 3, 0)
        return matrices.matmul(increments.T).permute(3, 0, 1, 2)

    def forward(self, increments: torch.Tensor) -> torch.Tensor:
        """Exponentiate the projected increments to obtain group elements."""
        return rescaled_matrix_exp(self.project_increments(increments))


class UnitaryGenerators(_GeneratorBank):
    """Directly learned complex generators projected onto the unitary Lie algebra."""

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(input_size, matrix_size, heads, dtype=torch.cfloat)
        self.reset_parameters()

    def reset_parameters(self):
        """Apply the original normal initialization of skew-Hermitian matrices."""
        n = self.matrix_size
        batch_shape = self.A.shape[:-2]
        diagonal = self.A.new_empty((*batch_shape, n))
        nn.init.normal_(diagonal, std=1)
        diagonal = diagonal.imag * 1j
        off_diagonal = self.A.new_empty((*batch_shape, 2 * n, n))
        nn.init.normal_(off_diagonal, std=1)
        real_upper = torch.triu(off_diagonal[..., :n, :n], 1).real.to(self.A.dtype)
        imag_upper = torch.triu(off_diagonal[..., n:, :n], 1).imag.to(self.A.dtype) * 1j
        scale = self.A.new_tensor([2]).sqrt()
        real_part = (real_upper - real_upper.transpose(-2, -1)) / scale
        imag_part = (imag_upper + imag_upper.transpose(-2, -1)) / scale
        with torch.no_grad():
            self.A.copy_(real_part + imag_part + torch.diag_embed(diagonal))

    def _matrix_parameters(self):
        return (self.A - torch.conj(self.A.transpose(-2, -1))) / 2


class OrthogonalGenerators(_GeneratorBank):
    """Directly learned real generators projected onto skew-symmetric matrices."""

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(input_size, matrix_size, heads, dtype=torch.float)
        self.reset_parameters()

    def reset_parameters(self):
        """Apply the original normal initialization of skew-symmetric matrices."""
        n = self.matrix_size
        coefficients = self.A.new_empty((*self.A.shape[:-2], 2 * n, n))
        nn.init.normal_(coefficients, std=1)
        upper = torch.triu(coefficients[..., :n, :n], 1).real
        skew = (upper - upper.transpose(-2, -1)) / self.A.real.new_tensor(2).sqrt()
        with torch.no_grad():
            self.A.copy_(skew)

    def _matrix_parameters(self):
        return (self.A - self.A.transpose(-2, -1)) / 2


class RestrictedOrthogonalGenerators(_GeneratorBank):
    """Directly learned coefficients for tridiagonal skew-symmetric generators."""

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(
            input_size, matrix_size, heads, dtype=torch.float, restricted=True
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.A, std=1)

    def _matrix_parameters(self):
        matrices = self.A.new_zeros(
            self.input_size, self.heads, self.matrix_size, self.matrix_size
        )
        indices = torch.arange(self.matrix_size - 1, device=self.A.device)
        matrices[..., indices, indices + 1] = self.A
        return (matrices - matrices.transpose(-2, -1)) / 2
