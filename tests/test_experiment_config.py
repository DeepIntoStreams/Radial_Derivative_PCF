"""Check the public experiment configuration against the archived run table."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from models import MODELS
from run_experiments import make_environment, model_specification, parse_args, seeds_for_repeat


ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfigurationTests(unittest.TestCase):
    def test_defaults_and_seeds_match_all_reference_runs(self):
        args = parse_args([])
        environment = make_environment(args)
        with (ROOT / "reference_results" / "per_run.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 45)
        self.assertEqual(set(args.models), {row["model"] for row in rows})
        self.assertEqual(args.repeats, 5)
        integer_fields = {
            "increments": "increments", "matrix_size": "matrix_size", "heads": "heads",
            "train_size": "train_size", "validation_size": "validation_size",
            "test_pool_size": "test_pool_size", "training_steps": "steps",
            "batch_size": "batch_size", "feature_batch_size": "feature_batch_size",
            "test_size": "test_size", "num_tests": "num_tests", "num_permutations": "num_permutations",
        }
        for row in rows:
            with self.subTest(model=row["model"], repeat=row["repeat"]):
                for column, attribute in integer_fields.items():
                    self.assertEqual(getattr(args, attribute), int(row[column]), column)
                self.assertEqual(args.alpha, float(row["alpha"]))
                self.assertEqual(environment.angular_velocity, float(row["angular_velocity"]))
                self.assertEqual(environment.mean_reversion, float(row["mean_reversion"]))
                _, kwargs, group = model_specification(args, row["model"])
                self.assertEqual(group, row["group"])
                self.assertEqual(kwargs.get("normalize_directions", False), row["normalize_directions"] == "true")
                self.assertEqual(kwargs.get("bound_scales", False), row["bound_scales"] == "true")
                self.assertEqual(MODELS[row["model"]].default_learning_rate, float(row["learning_rate"]))
                if row["finite_difference_step"]:
                    self.assertEqual(kwargs["finite_difference_step"], float(row["finite_difference_step"]))
                if row["scale_upper_bound"]:
                    self.assertEqual(float(row["scale_lower_bound"]), 0.1)
                    self.assertEqual(float(row["scale_upper_bound"]), 0.9)
                    self.assertEqual(float(row["initial_scale"]), 0.5)
                    self.assertNotIn("scale_upper_bound", kwargs)
                    self.assertNotIn("initial_scale", kwargs)
                seeds = seeds_for_repeat(args.seed, int(row["repeat"]), environment)
                self.assertEqual(set(seeds), {"train_data", "validation_data", "test_data",
                                             "initialization", "training", "testing"})
                for name, seed in seeds.items():
                    self.assertEqual(seed, int(row["seed_" + name]), name)

    def test_command_line_options_override_configuration(self):
        args = parse_args(["--config", str(ROOT / "configs" / "smoke.json"),
                           "--steps", "3", "--models", "Jet-1", "--device", "cpu"])
        self.assertEqual(args.steps, 3)
        self.assertEqual(args.models, ["Jet-1"])
        self.assertEqual(args.validation_size, 12)
        self.assertEqual(args.device, "cpu")

    def test_invalid_configuration_does_not_silently_change_experiment(self):
        invalid = [
            {"train_size": 2.5},
            {"repeats": True},
            {"unknown_option": 1},
            {"bound_scales": False},
            {"normalize_directions": False},
            {"alpha": 1.0},
        ]
        for document in invalid:
            with self.subTest(config=document), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    parse_args(["--config", str(path)])
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
