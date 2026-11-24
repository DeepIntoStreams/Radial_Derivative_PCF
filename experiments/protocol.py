"""Training, independent validation, and frozen-model permutation testing."""

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .randomness import preserve_rng_state


@dataclass(frozen=True)
class Settings:
    train_size: int = 10_000
    validation_size: int = 1024
    test_pool_size: int = 10_000
    steps: int = 500
    batch_size: int = 1024
    num_tests: int = 20
    test_size: int = 200
    num_permutations: int = 500
    feature_batch_size: int = 256
    alpha: float = 0.05

    def validate(self):
        for name, value in asdict(self).items():
            if name != "alpha" and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        if self.batch_size > self.train_size:
            raise ValueError("batch_size cannot exceed train_size")
        if self.validation_size < 2:
            raise ValueError("validation_size must be at least two")
        if self.test_pool_size < 2 * self.test_size:
            raise ValueError("test_pool_size must be at least twice test_size")
        return self


def select_device(requested="auto"):
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation cannot use it")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                          else "cpu" if requested == "auto" else requested)
    if device.type == "cuda":
        # Catch device/driver failures before generating large simulation pools.
        torch.ones(1, device=device).sum().item()
    return device


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def feature_distance(first, second):
    """Squared distance of feature means, averaged over blocks and heads."""
    difference = first.mean(dim=0) - second.mean(dim=0)
    return difference.abs().square().sum(dim=(-2, -1)).mean()


def validation_statistics(first, second):
    """Return unbiased linear-feature MMD squared and a power proxy.

    The score divides MMD squared by the estimated alternative standard error
    2*sqrt(Var(<X, delta>)/n + Var(<Y, delta>)/m), where delta is the difference
    of feature means. Complex inner products use their real part. A relative
    variance floor makes the score invariant to a common feature rescaling.
    This is a model-selection criterion, not a calibrated hypothesis test.
    """
    if len(first) < 2 or len(second) < 2:
        raise ValueError("Validation requires at least two paths per law")
    if first.shape[1:] != second.shape[1:]:
        raise ValueError("Validation feature shapes must agree")
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise FloatingPointError("Non-finite validation features")
    dtype = torch.complex128 if first.is_complex() or second.is_complex() else torch.float64
    x, y = first.flatten(1).to(dtype=dtype), second.flatten(1).to(dtype=dtype)
    divisor = math.prod(first.shape[1:-2])
    scale = torch.maximum(x.abs().max(), y.abs().max())
    if scale == 0:
        return {"validation_distance": 0.0, "validation_score": 0.0}
    x, y = x / scale, y / scale
    center = (x.mean(0) + y.mean(0)) / 2
    x, y = x - center, y - center
    mean_x, mean_y = x.mean(0), y.mean(0)
    delta = mean_x - mean_y
    n, m = len(x), len(y)
    variance_x = (x - mean_x).abs().square().sum() / (n - 1)
    variance_y = (y - mean_y).abs().square().sum() / (m - 1)
    distance = delta.abs().square().sum() - variance_x / n - variance_y / m
    influence_x = (x * delta.conj()).sum(1).real
    influence_y = (y * delta.conj()).sum(1).real
    variance = 4 * (influence_x.var(unbiased=True) / n
                    + influence_y.var(unbiased=True) / m)
    energy = (x.abs().square().sum(1).mean()
              + y.abs().square().sum(1).mean()) / 2
    regularizer = 1e-8 * energy.square() * (1 / n + 1 / m)
    score = distance / (variance + regularizer).sqrt() if energy > 0 else distance * 0
    original_distance = distance * scale.square() / divisor
    return {"validation_distance": _number(original_distance),
            "validation_score": _number(score)}


def fit_model(model, train_p, train_q, settings, device, seed,
              learning_rate, on_step=None, progress=True, *,
              validation_p=None, validation_q=None):
    """Fit with Adam and restore the best independently validated iterate.

    Validation uses the entire supplied fixed dataset after every update.
    Omitting both validation tensors preserves the final-iterate API used by
    older callers; experiment entry points always supply independent tensors.
    Returned minibatch objectives are measured before the optimizer update;
    validation metrics describe the parameters after that update.
    """
    settings.validate()
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if (validation_p is None) != (validation_q is None):
        raise ValueError("Supply both validation_p and validation_q")
    if validation_p is not None and min(len(validation_p), len(validation_q)) < 2:
        raise ValueError("Validation requires at least two paths per law")
    model.to(device).train().requires_grad_(True)
    loader_p = DataLoader(train_p.to(device), settings.batch_size, shuffle=True)
    loader_q = DataLoader(train_q.to(device), settings.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.0, 0.9))
    torch.manual_seed(seed)
    history = []
    best_state, best_score, best_step = None, -math.inf, 0
    logging_seconds = 0.0
    synchronize(device)
    start = time.perf_counter()
    for step in tqdm(range(1, settings.steps + 1), desc="Fit", disable=not progress):
        # Draw a distinct batch from a fresh shuffle at every update.
        p, q = next(iter(loader_p)), next(iter(loader_q))
        optimizer.zero_grad()
        loss = -feature_distance(model(p), model(q))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training objective at step {step}")
        loss.backward()
        optimizer.step()
        row = {"step": step, "loss": float(loss.detach()), "distance": -float(loss.detach())}
        if hasattr(model, "lambdas"):
            with torch.no_grad():
                scales = model.lambdas()
                row.update(lambda_min=_number(scales.min()),
                           lambda_max=_number(scales.max()),
                           lambda_mean=_number(scales.mean()))
                maps = model.normalized_maps().reshape(len(scales), -1)
                residual = (torch.linalg.vector_norm(maps, dim=1) - 1).abs().max()
                row["direction_norm_residual"] = _number(residual)
        if validation_p is not None:
            with preserve_rng_state():
                model.eval()
                first = cache_features(model, validation_p, settings.feature_batch_size, device)
                second = cache_features(model, validation_q, settings.feature_batch_size, device)
                row.update(validation_statistics(first, second))
                model.train()
            if row["validation_score"] > best_score:
                best_score, best_step = row["validation_score"], step
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
            row.update(best_step=best_step, best_validation_score=best_score)
        history.append(row)
        if on_step is not None:
            synchronize(device)
            logging_start = time.perf_counter()
            on_step(row)
            logging_seconds += time.perf_counter() - logging_start
    synchronize(device)
    seconds = time.perf_counter() - start - logging_seconds
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_step = best_step if validation_p is not None else settings.steps
    model.best_validation_score = best_score if validation_p is not None else None
    model.eval().requires_grad_(False)
    return history, seconds


def cache_features(model, paths, batch_size, device):
    """Compute each held-out path's features once, before any relabeling."""
    with torch.no_grad():
        return torch.cat([model(batch.to(device)).detach().cpu()
                          for batch in paths.split(batch_size)])


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError("A test statistic is not finite")
    return result


def permutation_tests(model, test_p, test_q, settings, device, seed,
                      on_trial=None, progress=True):
    """Estimate P/Q power and Q/Q type-I error using independent test pools.

    Within each trial, Q1 and Q2 are disjoint. The same balanced relabelings
    calibrate P/Q and Q1/Q2. Across trials, paths may be reused from the pools,
    exactly as in the reference experiment. No fitting happens here.
    """
    settings.validate()
    n = settings.test_size
    if len(test_p) < n or len(test_q) < 2 * n:
        raise ValueError("Insufficient held-out paths for P/Q and disjoint Q/Q groups")
    generator = torch.Generator().manual_seed(seed)
    rows = []
    counts = {"P_vs_Q": 0, "Q_vs_Q": 0}
    with torch.no_grad():
        test_p = cache_features(model, test_p, settings.feature_batch_size, device)
        test_q = cache_features(model, test_q, settings.feature_batch_size, device)
        for trial in tqdm(range(1, settings.num_tests + 1), desc="Test", disable=not progress):
            indices = torch.randperm(len(test_p), generator=generator)
            q_indices = indices if len(test_p) == len(test_q) else torch.randperm(
                len(test_q), generator=generator)
            p = test_p[indices[:n]].to(device)
            q1, q2 = test_q[q_indices[:n]].to(device), test_q[q_indices[n:2 * n]].to(device)
            pools = {"P_vs_Q": torch.cat((p, q1)), "Q_vs_Q": torch.cat((q1, q2))}

            def statistic(name, order):
                first, second = order[:n], order[n:]
                return _number(feature_distance(pools[name][first], pools[name][second]))

            null_statistics = {name: [] for name in pools}
            for _ in range(settings.num_permutations):
                order = torch.randperm(2 * n, generator=generator)
                for name in pools:
                    null_statistics[name].append(statistic(name, order))
            for name in pools:
                observed = statistic(name, torch.arange(2 * n))
                critical = float(np.quantile(null_statistics[name], 1 - settings.alpha))
                reject = observed > critical  # Strict inequality is the upstream rule.
                counts[name] += int(reject)
                rows.append({"trial": trial, "comparison": name, "statistic": observed,
                             "critical_value": critical, "reject": reject})
            if on_trial is not None:
                on_trial({"trial": trial, "power": counts["P_vs_Q"] / trial,
                          "type1_error": counts["Q_vs_Q"] / trial})
    return {"power": counts["P_vs_Q"] / settings.num_tests,
            "type1_error": counts["Q_vs_Q"] / settings.num_tests}, rows
