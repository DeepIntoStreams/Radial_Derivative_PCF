"""Radial derivatives with optional independent direction and scale learning.

Normalized models use B=lambda M with unit stacked Frobenius norm for each
head's M and a separate positive lambda, optionally bounded to (0.1, 0.9).
Direct models learn B itself and differentiate along M=B/||B|| at lambda=||B||.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ._projections import (
    OrthogonalGenerators,
    UnitaryGenerators,
    rescaled_matrix_exp,
)


def validate_scale_parameters(normalize_directions, bound_scales):
    """Validate the direction/scale parameterization flags."""
    if not isinstance(normalize_directions, bool):
        raise ValueError("normalize_directions must be a boolean.")
    if not isinstance(bound_scales, bool):
        raise ValueError("bound_scales must be a boolean.")
    if bound_scales and not normalize_directions:
        raise ValueError("bound_scales requires normalize_directions=True.")


class DerivativeModel(nn.Module):
    """Shared calculations for jets and moving-frame matrix signatures.

    Inputs are already time-augmented observations, with shape (N, T, d).
    An origin is prepended, as in the original development-distance models.
    Each returned matrix block has shape (N, heads, matrix_size, matrix_size).
    """

    default_learning_rate = 0.05

    def __init__(
        self,
        input_size: int,
        matrix_size: int = 5,
        heads: int = 8,
        group: str = "unitary",
        normalize_directions: bool = False,
        bound_scales: bool = False,
    ) -> None:
        super().__init__()
        choices = {"unitary": UnitaryGenerators, "orthogonal": OrthogonalGenerators}
        if group not in choices:
            raise ValueError("group must be 'unitary' or 'orthogonal'.")
        self.projection = choices[group](input_size, matrix_size, heads)
        self.input_size = input_size
        self.matrix_size = matrix_size
        self.heads = heads
        self.group = group
        validate_scale_parameters(normalize_directions, bound_scales)
        self.normalize_directions = normalize_directions
        self.bound_scales = bound_scales
        if normalize_directions:
            radii = self._generator_radii().detach()
            if bound_scales:
                # Zero logits initialize every bounded scale at 0.5.
                self.raw_lambdas = nn.Parameter(torch.zeros_like(radii))
            else:
                # Inverse softplus preserves the initial effective map.
                self.raw_lambdas = nn.Parameter(radii + torch.log(-torch.expm1(-radii)))
        else:
            self.register_parameter("raw_lambdas", None)

    def _generator_radii(self) -> torch.Tensor:
        generators = self.projection.generators().reshape(self.heads, -1)
        return torch.linalg.vector_norm(generators, dim=1)

    def normalized_maps(self) -> torch.Tensor:
        """Return unit-norm skew-Hermitian or skew-symmetric maps per head.

        A zero direction uses the first real skew-symmetric basis matrix;
        its scale remains independently trainable in normalized mode.
        """
        generators = self.projection.generators()
        radii = torch.linalg.vector_norm(generators.reshape(self.heads, -1), dim=1)
        threshold = torch.finfo(radii.dtype).tiny
        normalized = generators / radii.clamp_min(threshold).reshape(-1, 1, 1, 1)
        fallback = torch.zeros_like(generators)
        if self.matrix_size >= 2:
            fallback[:, 0, 0, 1] = 1 / math.sqrt(2)
            fallback[:, 0, 1, 0] = -1 / math.sqrt(2)
        elif self.group == "unitary":
            fallback[:, 0, 0, 0] = 1j
        else:
            raise ValueError("Unit-norm orthogonal directions require matrix_size >= 2.")
        return torch.where((radii > threshold).reshape(-1, 1, 1, 1), normalized, fallback)

    def lambdas(self) -> torch.Tensor:
        """Return each head's learned radial scale or direct generator norm."""
        if self.normalize_directions:
            # real also supports moving the complete unitary model to complex128.
            raw = self.raw_lambdas.real
            if self.bound_scales:
                return 0.1 + 0.8 * torch.sigmoid(raw)
            return F.softplus(raw).clamp_min(torch.finfo(raw.dtype).tiny)
        return self._generator_radii()

    def projected_increments(self, paths: torch.Tensor) -> torch.Tensor:
        """Return B(delta x_j), including the segment from the origin."""
        if paths.ndim != 3 or paths.shape[-1] != self.input_size:
            raise ValueError("paths must have shape (N, T, input_size).")
        if paths.shape[1] < 1:
            raise ValueError("paths must contain at least one observation.")
        paths = paths.to(dtype=self.projection.A.dtype, device=self.projection.A.device)
        vertices = torch.cat((torch.zeros_like(paths[:, :1]), paths), dim=1)
        increments = vertices[:, 1:] - vertices[:, :-1]
        flat = increments.reshape(-1, self.input_size)
        if self.normalize_directions:
            maps = self.normalized_maps() * self.lambdas().reshape(-1, 1, 1, 1)
            projected = maps.permute(0, 2, 3, 1).matmul(flat.T).permute(3, 0, 1, 2).contiguous()
        else:
            projected = self.projection.project_increments(flat)
        return projected.reshape(
            paths.shape[0], paths.shape[1], self.heads,
            self.matrix_size, self.matrix_size,
        )

    def _identity(self, projected: torch.Tensor) -> torch.Tensor:
        identity = torch.eye(
            self.matrix_size, dtype=projected.dtype, device=projected.device
        )
        return identity.expand(projected.shape[0], self.heads, -1, -1)

    def radial_directions(self, projected: torch.Tensor) -> torch.Tensor:
        """Return M(delta x)=B(delta x)/lambda for each head.

        Direct mode retains the original 1e-12 radius floor and zero-map
        convention. Normalized mode uses its independently learned scale.
        """
        if self.normalize_directions:
            radii = self.lambdas()
        else:
            generators = self.projection.generators().reshape(self.heads, -1)
            radii = torch.linalg.vector_norm(generators, dim=1).clamp_min(1e-12)
        return projected / radii.reshape(1, 1, self.heads, 1, 1)

    def _development(
        self,
        projected: torch.Tensor,
        directions: torch.Tensor,
        radial_shift: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        factors = rescaled_matrix_exp(projected + radial_shift * directions)
        value = self._identity(projected)
        for factor in factors.unbind(dim=1):
            value = value @ factor
        return value

    def development(
        self, paths: torch.Tensor, radial_shift: float | torch.Tensor = 0.0
    ) -> torch.Tensor:
        """Evaluate U(r+radial_shift), allowing radial autodifferentiation at zero."""
        projected = self.projected_increments(paths)
        return self._development(
            projected, self.radial_directions(projected), radial_shift
        )

    def taylor_jets(self, paths: torch.Tensor, order: int) -> list[torch.Tensor]:
        """Return J_q = U^(q)(r)/q!, for q=0,...,order.

        For A=M(delta x) and E=exp(B(delta x)), the product rule is
        J_q(new) = sum_{j=0}^q J_{q-j}(old) A^j E / j!.
        Only one exponential is needed for each path increment.
        """
        if not isinstance(order, int) or order < 0:
            raise ValueError("order must be a nonnegative integer.")
        projected = self.projected_increments(paths)
        directions = self.radial_directions(projected)
        factors = rescaled_matrix_exp(projected)
        identity = self._identity(projected)
        jets = [identity] + [torch.zeros_like(identity) for _ in range(order)]
        for generator, exponential in zip(
            directions.unbind(dim=1), factors.unbind(dim=1)
        ):
            local = [exponential]
            power = identity
            for degree in range(1, order + 1):
                power = power @ generator
                local.append((power @ exponential) / math.factorial(degree))
            jets = [
                sum(jets[degree - q] @ local[q] for q in range(degree + 1))
                for degree in range(order + 1)
            ]
        return jets

    def signature_blocks(self, paths: torch.Tensor, depth: int) -> torch.Tensor:
        """Return moving-frame levels D_r = J_r U*, omitting level zero.

        The adjoint * is the conjugate transpose for unitary matrices and the
        transpose for real orthogonal matrices.
        """
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer.")
        jets = self.taylor_jets(paths, depth)
        adjoint = jets[0].mH
        return torch.stack([jet @ adjoint for jet in jets[1:]], dim=1)

    def finite_difference_blocks(
        self, paths: torch.Tensor, step: float
    ) -> torch.Tensor:
        """Return U(r) and [U(r+step)-U(r-step)]/(2 step)."""
        projected = self.projected_increments(paths)
        directions = self.radial_directions(projected)
        center = self._development(projected, directions)
        plus = self._development(projected, directions, step)
        minus = self._development(projected, directions, -step)
        return torch.stack((center, (plus - minus) / (2.0 * step)), dim=1)
