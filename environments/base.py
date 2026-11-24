"""Common contract and sampling helpers for path environments."""

from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral
from typing import Iterator, Protocol

import numpy as np
import torch


TIME_CONVENTION = "(i+1)/(increments+1), i=0,...,increments; no prepended origin"


class PathEnvironment(Protocol):
    """Supply CPU float32 observations with time in the first coordinate."""

    name: str

    @property
    def input_size(self) -> int: ...

    def config(self) -> dict: ...

    def sample(self, law: str, size: int, seed: int) -> torch.Tensor: ...

    def sample_pair(self, size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]: ...


def positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def nonnegative_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return int(seed)


def validate_sampling(law: str, size: int, seed: int) -> tuple[int, int]:
    if law not in ("p", "q"):
        raise ValueError("law must be 'p' or 'q'")
    return positive_integer(size, "size"), nonnegative_seed(seed)


def pair_seeds(seed: int) -> tuple[int, int]:
    """Derive independent reproducible law streams without global RNG changes."""
    children = np.random.SeedSequence(nonnegative_seed(seed)).spawn(2)
    return tuple(int(child.generate_state(1)[0]) for child in children)


@contextmanager
def local_numpy_seed(seed: int) -> Iterator[None]:
    """Temporarily seed NumPy for libraries using its legacy global generator."""
    seed = nonnegative_seed(seed)
    if seed >= 2**32:
        seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


def add_time(paths: torch.Tensor) -> torch.Tensor:
    """Use the upstream BM/fBM time convention; models prepend the origin."""
    length = paths.shape[1]
    times = torch.linspace(1.0 / length, 1.0, length, dtype=paths.dtype)
    times = times.view(1, length, 1).expand(paths.shape[0], -1, -1)
    return torch.cat((times, paths), dim=-1)
