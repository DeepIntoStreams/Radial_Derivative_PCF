"""Numerical identities and statistical conventions used by the experiment.

Run from the repository root with ``python -m unittest discover -s tests -v``.
These small CPU checks do not estimate the manuscript's test powers.
"""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from environments.ou import RotationalOU
from experiments.protocol import (
    Settings,
    fit_model,
    permutation_tests,
    validation_statistics,
)
from experiments.results import save_checkpoint
from models import DERIVATIVE_MODELS, MODELS, create_model, load_checkpoint


def setUpModule():
    torch.set_num_threads(1)


def double_precision(model):
    """Preserve real scale parameters when promoting complex generators."""
    for parameter in model.parameters():
        parameter.data = parameter.data.to(
            torch.complex128 if parameter.is_complex() else torch.float64
        )
    return model


def small_paths():
    return torch.tensor(
        [
            [[0.25, 0.3, -0.1], [0.5, -0.2, 0.4], [1.0, 0.1, 0.2]],
            [[0.25, -0.1, 0.2], [0.5, 0.2, -0.3], [1.0, -0.2, 0.1]],
        ],
        dtype=torch.float64,
    )


class EnvironmentTests(unittest.TestCase):
    def test_exact_transition_and_time_coordinate(self):
        """A prescribed innovation checks the exact SDE transition directly."""
        initial = np.array([[1.0, 0.0], [0.0, 1.0]])
        innovation = np.array([[0.5, -0.25], [-0.5, 0.25]])

        class PrescribedNormals:
            def __init__(self):
                self.calls = 0

            def standard_normal(self, shape):
                if shape != (2, 2):
                    raise AssertionError(f"Unexpected normal shape: {shape}")
                self.calls += 1
                return (initial if self.calls == 1 else innovation).copy()

        environment = RotationalOU(angular_velocity=0.2, mean_reversion=2, increments=1)
        for law, angle in [("p", 0.2), ("q", -0.2)]:
            with self.subTest(law=law):
                normals = PrescribedNormals()
                with patch("environments.ou.np.random.default_rng", return_value=normals):
                    paths = environment.sample(law, size=2, seed=123)
                deterministic = math.exp(-2) * np.array(
                    [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
                )
                expected = deterministic + math.sqrt(1 - math.exp(-4)) * innovation
                np.testing.assert_allclose(paths[:, 0, 1:], initial, rtol=0, atol=0)
                np.testing.assert_allclose(paths[:, 1, 1:], expected, rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(paths[:, :, 0], [[0.5, 1], [0.5, 1]])
                self.assertEqual(normals.calls, 2)

    def test_stationary_marginals_and_reproducible_independent_laws(self):
        environment = RotationalOU(increments=8)
        p, q = environment.sample_pair(10_000, seed=728)
        p_again, q_again = environment.sample_pair(10_000, seed=728)
        self.assertTrue(torch.equal(p, p_again))
        self.assertTrue(torch.equal(q, q_again))
        self.assertFalse(torch.equal(p[:, :, 1:], q[:, :, 1:]))
        # Fixed seeds and loose moment tolerances keep this distributional
        # sanity check insensitive to ordinary Monte Carlo fluctuations.
        for paths in [p, q]:
            self.assertTrue(torch.isfinite(paths).all())
            for index in [0, -1]:
                observations = paths[:, index, 1:].double()
                torch.testing.assert_close(
                    observations.mean(0), torch.zeros(2, dtype=torch.float64),
                    atol=0.05, rtol=0,
                )
                torch.testing.assert_close(
                    torch.cov(observations.T), torch.eye(2, dtype=torch.float64),
                    atol=0.08, rtol=0,
                )


class FeatureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(54)

    def test_baseline_groups_and_restricted_structure(self):
        for name in ["PCFD", "OPCFD", "RPCFD"]:
            with self.subTest(model=name):
                model = double_precision(create_model(name, input_size=3, matrix_size=3, heads=2))
                generators = model.projection.generators()
                torch.testing.assert_close(generators + generators.mH, torch.zeros_like(generators))
                values = model(small_paths())
                identity = torch.eye(3, dtype=values.dtype).expand_as(values)
                torch.testing.assert_close(values @ values.mH, identity, atol=2e-12, rtol=2e-12)
                if name != "PCFD":
                    self.assertFalse(values.is_complex())
                if name == "RPCFD":
                    indices = torch.arange(3)
                    forbidden = (indices[:, None] - indices[None, :]).abs() != 1
                    self.assertEqual(int(torch.count_nonzero(generators[..., forbidden])), 0)

    def test_normalized_directions_and_bounded_scales(self):
        for name in DERIVATIVE_MODELS:
            with self.subTest(model=name):
                model = double_precision(create_model(
                    name, input_size=3, matrix_size=3, heads=2,
                    normalize_directions=True, bound_scales=True,
                ))
                torch.testing.assert_close(
                    model.lambdas(), torch.full((2,), 0.5, dtype=torch.float64),
                    rtol=0, atol=0,
                )
                with torch.no_grad():
                    model.raw_lambdas.copy_(torch.tensor([-12.0, 12.0], dtype=torch.float64))
                maps = model.normalized_maps()
                torch.testing.assert_close(
                    maps.abs().square().sum(dim=(1, 2, 3)),
                    torch.ones(2, dtype=torch.float64), atol=2e-14, rtol=2e-14,
                )
                torch.testing.assert_close(maps + maps.mH, torch.zeros_like(maps))
                self.assertTrue(torch.all(model.lambdas() > 0.1))
                self.assertTrue(torch.all(model.lambdas() < 0.9))
                torch.testing.assert_close(
                    model.lambdas(), 0.1 + 0.8 * torch.sigmoid(model.raw_lambdas),
                    rtol=0, atol=0,
                )
                self.assertTrue(torch.isfinite(model(small_paths())).all())

    def test_jets_agree_with_radial_finite_differences(self):
        model = double_precision(create_model(
            "Jet-2", input_size=3, matrix_size=3, heads=2,
            normalize_directions=True, bound_scales=True,
        ))
        paths = small_paths()
        blocks = model(paths)
        step = 2e-4
        center = model.development(paths)
        plus, minus = model.development(paths, step), model.development(paths, -step)
        first = (plus - minus) / (2 * step)
        normalized_second = (plus - 2 * center + minus) / (2 * step**2)
        torch.testing.assert_close(blocks[:, 0], center, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(blocks[:, 1], first, atol=2e-8, rtol=2e-7)
        torch.testing.assert_close(blocks[:, 2], normalized_second, atol=2e-7, rtol=2e-6)

    def test_matrix_signature_matches_independent_moving_frame_recurrence(self):
        model = double_precision(create_model(
            "MS-3", input_size=3, matrix_size=3, heads=2,
            normalize_directions=True, bound_scales=True,
        ))
        paths = small_paths().to(torch.complex128)
        vertices = torch.cat((torch.zeros_like(paths[:, :1]), paths), dim=1)
        increments = vertices[:, 1:] - vertices[:, :-1]
        maps = model.normalized_maps()
        directions = torch.einsum("ntd,hdij->nthij", increments, maps)
        unitary = torch.eye(3, dtype=torch.complex128).expand(2, 2, 3, 3).clone()
        levels = [unitary.clone()] + [torch.zeros_like(unitary) for _ in range(3)]
        for direction in directions.unbind(dim=1):
            moving_increment = unitary @ direction @ unitary.mH
            powers = [torch.eye(3, dtype=torch.complex128).expand_as(unitary)]
            for order in range(1, 4):
                powers.append(powers[-1] @ moving_increment / order)
            levels = [
                sum(levels[order - j] @ powers[j] for j in range(order + 1))
                for order in range(4)
            ]
            unitary = unitary @ torch.linalg.matrix_exp(
                model.lambdas()[None, :, None, None] * direction
            )
        expected = torch.stack(levels[1:], dim=1)
        torch.testing.assert_close(model(paths), expected, atol=2e-12, rtol=2e-11)

    def test_all_nine_models_survive_checkpoint_roundtrip(self):
        for name in MODELS:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                kwargs = {"input_size": 3, "matrix_size": 3, "heads": 2}
                if name in DERIVATIVE_MODELS:
                    kwargs.update(normalize_directions=True, bound_scales=True)
                model = create_model(name, **kwargs).eval().requires_grad_(False)
                expected = model(small_paths())
                target = Path(folder) / "model.pt"
                save_checkpoint(target, model, name, kwargs, {"checkpoint_selection": "validation"})
                restored, metadata = load_checkpoint(target)
                torch.testing.assert_close(restored(small_paths()), expected, rtol=0, atol=0)
                self.assertEqual(metadata["model_name"], name)
                self.assertFalse(restored.training)
                self.assertTrue(all(not p.requires_grad for p in restored.parameters()))


class ValidationTests(unittest.TestCase):
    def test_fitting_restores_the_earliest_best_validation_iterate(self):
        torch.manual_seed(319)
        model = create_model("Jet-1", input_size=3, matrix_size=3, heads=2,
                             normalize_directions=True, bound_scales=True)
        environment = RotationalOU(increments=2)
        train = environment.sample_pair(8, seed=111)
        validation = environment.sample_pair(4, seed=222)
        settings = Settings(train_size=8, validation_size=4, test_pool_size=8,
                            steps=4, batch_size=4, num_tests=1, test_size=3,
                            num_permutations=19, feature_batch_size=4)
        states = []

        def record_state(row):
            states.append({key: value.detach().clone() for key, value in model.state_dict().items()})

        scores = [{"validation_distance": 1.0, "validation_score": value}
                  for value in [1.0, 3.0, 3.0, 0.0]]
        with patch("experiments.protocol.validation_statistics", side_effect=scores):
            history, _ = fit_model(model, *train, settings, "cpu", 333, 0.05,
                                   on_step=record_state, progress=False,
                                   validation_p=validation[0], validation_q=validation[1])
        self.assertEqual(len(history), 4)
        self.assertEqual(model.best_step, 2)
        self.assertEqual(model.best_validation_score, 3.0)
        for key, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, states[1][key], rtol=0, atol=0)
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_complex_features_match_real_vector_formula(self):
        generator = torch.Generator().manual_seed(917)
        first = torch.randn(5, 2, 2, 2, 2, dtype=torch.complex128, generator=generator)
        second = torch.randn(7, 2, 2, 2, 2, dtype=torch.complex128, generator=generator) + (0.4 + 0.2j)
        x = torch.view_as_real(first).flatten(1) / math.sqrt(4)
        y = torch.view_as_real(second).flatten(1) / math.sqrt(4)
        mean_x, mean_y = x.mean(0), y.mean(0)
        delta = mean_x - mean_y
        residual_x, residual_y = x - mean_x, y - mean_y
        distance = delta.square().sum() - residual_x.square().sum() / (len(x) * (len(x) - 1))
        distance -= residual_y.square().sum() / (len(y) * (len(y) - 1))
        variance = 4 * (
            (residual_x @ delta).square().sum() / (len(x) * (len(x) - 1))
            + (residual_y @ delta).square().sum() / (len(y) * (len(y) - 1))
        )
        center = (mean_x + mean_y) / 2
        energy = ((x - center).square().sum(1).mean() + (y - center).square().sum(1).mean()) / 2
        score = distance / torch.sqrt(variance + 1e-8 * energy.square() * (1 / len(x) + 1 / len(y)))
        result = validation_statistics(first, second)
        self.assertAlmostEqual(result["validation_distance"], float(distance), places=12)
        self.assertAlmostEqual(result["validation_score"], float(score), places=12)
        scaled = validation_statistics(7 * first, 7 * second)
        self.assertAlmostEqual(scaled["validation_distance"], 49 * float(distance), places=10)
        self.assertAlmostEqual(scaled["validation_score"], float(score), places=12)

    def test_constant_features_have_zero_validation_score(self):
        features = torch.full((4, 2, 2, 2, 2), 3 + 2j, dtype=torch.complex128)
        self.assertEqual(validation_statistics(features, features),
                         {"validation_distance": 0.0, "validation_score": 0.0})


class IdentityFeatures(nn.Module):
    def forward(self, paths):
        return paths


class PermutationTests(unittest.TestCase):
    def test_statistics_and_quantiles_match_manual_balanced_relabeling(self):
        first = torch.tensor([-2, -1.1, 0, 0.2, 0.7, 1.1, 2.5, 3.1, 4, 5], dtype=torch.float64)
        second = torch.tensor([-3, -2.1, -1, -0.2, 0.1, 0.6, 1, 1.7, 2.2, 2.9], dtype=torch.float64)
        settings = Settings(train_size=4, validation_size=2, test_pool_size=10,
                            steps=1, batch_size=2, num_tests=3, test_size=3,
                            num_permutations=19, feature_batch_size=4, alpha=0.05)
        rates, rows = permutation_tests(
            IdentityFeatures(), first.reshape(-1, 1, 1, 1, 1),
            second.reshape(-1, 1, 1, 1, 1), settings, "cpu", 972, progress=False,
        )
        generator = torch.Generator().manual_seed(972)
        expected_rows = []
        counts = {"P_vs_Q": 0, "Q_vs_Q": 0}
        n = settings.test_size
        for trial in range(1, settings.num_tests + 1):
            selected = torch.randperm(len(first), generator=generator).tolist()
            p = [float(first[i]) for i in selected[:n]]
            q1 = [float(second[i]) for i in selected[:n]]
            q2 = [float(second[i]) for i in selected[n:2 * n]]
            pools = {"P_vs_Q": p + q1, "Q_vs_Q": q1 + q2}

            def statistic(values, order):
                return (sum(values[i] for i in order[:n]) / n
                        - sum(values[i] for i in order[n:]) / n) ** 2

            null = {key: [] for key in pools}
            for _ in range(settings.num_permutations):
                order = torch.randperm(2 * n, generator=generator).tolist()
                for key, values in pools.items():
                    null[key].append(statistic(values, order))
            for key, values in pools.items():
                observed = statistic(values, list(range(2 * n)))
                critical = float(np.quantile(null[key], 1 - settings.alpha))
                reject = observed > critical
                expected_rows.append((trial, key, observed, critical, reject))
                counts[key] += int(reject)
        for actual, expected in zip(rows, expected_rows):
            trial, comparison, observed, critical, reject = expected
            self.assertEqual((actual["trial"], actual["comparison"], actual["reject"]),
                             (trial, comparison, reject))
            self.assertAlmostEqual(actual["statistic"], observed, places=12)
            self.assertAlmostEqual(actual["critical_value"], critical, places=12)
        self.assertEqual(rates["power"], counts["P_vs_Q"] / settings.num_tests)
        self.assertEqual(rates["type1_error"], counts["Q_vs_Q"] / settings.num_tests)

    def test_strict_quantile_rule_never_rejects_identical_constants(self):
        features = torch.ones(8, 1, 1, 1, 1)
        settings = Settings(train_size=4, validation_size=2, test_pool_size=8,
                            steps=1, batch_size=2, num_tests=2, test_size=3,
                            num_permutations=19, feature_batch_size=4)
        rates, rows = permutation_tests(
            IdentityFeatures(), features, features, settings, "cpu", 321, progress=False,
        )
        self.assertEqual(rates, {"power": 0.0, "type1_error": 0.0})
        self.assertTrue(all(row["statistic"] == row["critical_value"] == 0 for row in rows))
        self.assertTrue(all(not row["reject"] for row in rows))


if __name__ == "__main__":
    unittest.main()
