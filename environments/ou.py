"""Stationary planar OU processes with opposite rotational drifts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import ClassVar

import numpy as np
import torch

from .base import TIME_CONVENTION, add_time, pair_seeds, positive_integer, validate_sampling


@dataclass(frozen=True)
class RotationalOU:
    """P rotates at +angular_velocity and Q at -angular_velocity.

    Spatial observations use the exact OU transition on the physical grid
    i/increments. The time feature follows the upstream BM/fBM convention
    (i+1)/(increments+1) so every environment uses the same model interface.
    This differs from the legacy OU runner's time feature i/increments.
    """

    angular_velocity: float = 0.2
    mean_reversion: float = 2.0
    increments: int = 32
    name: ClassVar[str] = "ou"

    def __post_init__(self) -> None:
        if not math.isfinite(self.angular_velocity):
            raise ValueError("angular_velocity must be finite")
        if not math.isfinite(self.mean_reversion) or self.mean_reversion <= 0:
            raise ValueError("mean_reversion must be finite and positive")
        positive_integer(self.increments, "increments")

    @property
    def input_size(self) -> int:
        return 3

    def config(self) -> dict:
        return {
            "name": self.name,
            **asdict(self),
            "dimension": 2,
            "input_size": self.input_size,
            "horizon": 1.0,
            "time_convention": TIME_CONVENTION,
        }

    def sample(self, law: str, size: int, seed: int) -> torch.Tensor:
        """Return exact stationary grid observations as CPU float32 tensors."""
        size, seed = validate_sampling(law, size, seed)
        rng = np.random.default_rng(seed)
        dt = 1.0 / self.increments
        contraction = math.exp(-self.mean_reversion * dt)
        sign = 1.0 if law == "p" else -1.0
        angle = sign * self.angular_velocity * dt
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
            dtype=np.float64,
        )
        transition = contraction * rotation
        innovation_scale = math.sqrt(-math.expm1(-2.0 * self.mean_reversion * dt))
        paths = np.empty((size, self.increments + 1, 2), dtype=np.float32)
        paths[:, 0] = rng.standard_normal((size, 2)).astype(np.float32)
        for step in range(self.increments):
            paths[:, step + 1] = (
                paths[:, step] @ transition.T
                + innovation_scale * rng.standard_normal((size, 2))
            ).astype(np.float32)
        return add_time(torch.from_numpy(paths))

    def sample_pair(self, size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate independent stationary P and Q paths."""
        p_seed, q_seed = pair_seeds(seed)
        return self.sample("p", size, p_seed), self.sample("q", size, q_seed)
