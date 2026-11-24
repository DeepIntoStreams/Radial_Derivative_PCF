"""Fit and evaluate the nine models in the normalized-bounded OU experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from environments.ou import RotationalOU
from experiments.protocol import Settings, fit_model, permutation_tests, select_device, synchronize
from experiments.results import save_checkpoint, write_csv, write_json
from experiments.resume import RunStore, config_fingerprint
from models import DERIVATIVE_MODELS, MODELS, create_model


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "normalized_bounded.json"
MODEL_NAMES = ("RPCFD", "PCFD", "OPCFD", "Jet-1", "Jet-2", "MS-1", "MS-2", "MS-3", "FD-Jet-1")
STREAM_NAMES = ("train_data", "test_data", "initialization", "training", "testing", "validation_data")


def _config_defaults(path, parser):
    """Validate JSON types before argparse can coerce, for example, 2.5 to 2."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("the configuration must be a JSON object")
        actions = {action.dest: action for action in parser._actions}
        fixed = {"normalize_directions": True, "bound_scales": True}
        defaults = {}
        for key, value in document.items():
            if key in fixed:
                if value is not fixed[key]:
                    raise ValueError(f"{key} must be true in this experiment")
                continue
            if key == "scale_upper_bound":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 0.9:
                    raise ValueError("scale_upper_bound is fixed at 0.9 in this experiment")
                continue
            if key not in actions or key in ("help", "config"):
                raise ValueError(f"unknown configuration option: {key}")
            action = actions[key]
            if value is None and key in ("torch_threads", "learning_rate"):
                defaults[key] = None
                continue
            if isinstance(action, argparse._StoreTrueAction):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a boolean")
            elif action.nargs == "+":
                if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
                    raise ValueError(f"{key} must be a nonempty list of strings")
            elif action.type is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} must be an integer")
            elif action.type is float:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{key} must be a finite number")
                value = float(value)
            elif action.type is Path:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be a nonempty path string")
                value = Path(value)
            elif not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            candidates = value if isinstance(value, list) else [value]
            if action.choices and any(item not in action.choices for item in candidates):
                raise ValueError(f"invalid value for {key}")
            defaults[key] = value
        return defaults
    except (OSError, ValueError, TypeError) as error:
        parser.error(f"Cannot read configuration {path}: {error}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON defaults; explicit command-line options take precedence.")
    parser.add_argument("--models", nargs="+", choices=["all", *MODEL_NAMES], default=list(MODEL_NAMES))
    parser.add_argument("--angular-velocity", type=float, default=0.2)
    parser.add_argument("--mean-reversion", type=float, default=2.0)
    parser.add_argument("--increments", type=int, default=32)
    parser.add_argument("--matrix-size", type=int, default=5)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--finite-difference-step", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float,
                        help="Override the model rate (RPCFD: 0.5; all others: 0.05).")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="Base seed for independent reproducible streams.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--torch-threads", type=int, help="Optional CPU thread count.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/normalized_bounded"))
    parser.add_argument("--quiet", action="store_true", help="Hide fit/test progress bars.")
    for field in fields(Settings):
        parser.add_argument("--" + field.name.replace("_", "-"),
                            type=float if field.name == "alpha" else int,
                            default=getattr(Settings(), field.name))
    preliminary, _ = parser.parse_known_args(argv)
    parser.set_defaults(**_config_defaults(preliminary.config, parser))
    args = parser.parse_args(argv)
    args.models = list(MODEL_NAMES) if "all" in args.models else list(dict.fromkeys(args.models))
    try:
        Settings(**{field.name: getattr(args, field.name) for field in fields(Settings)}).validate()
        if args.repeats < 1 or args.matrix_size < 2 or args.heads < 1:
            raise ValueError("repeats and heads must be positive, and matrix-size must be at least 2")
        if args.torch_threads is not None and args.torch_threads < 1:
            raise ValueError("torch-threads must be positive")
        if not 0 <= args.seed < 2**32:
            raise ValueError("seed must lie in [0, 2**32)")
        if not math.isfinite(args.finite_difference_step) or args.finite_difference_step <= 0:
            raise ValueError("finite-difference-step must be finite and positive")
        if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
            raise ValueError("learning-rate must be finite and positive")
        make_environment(args)  # Validate all process parameters before writing output.
        if args.output_dir.exists() and not args.output_dir.is_dir():
            raise ValueError("output-dir must be a directory")
    except ValueError as error:
        parser.error(str(error))
    return args


def make_environment(args):
    return RotationalOU(angular_velocity=args.angular_velocity,
                        mean_reversion=args.mean_reversion, increments=args.increments)


def model_specification(args, name, input_size=3):
    """Baseline maps are direct; Jet/MS/FD heads have unit directions and bounded scales."""
    kwargs = {"input_size": input_size, "matrix_size": args.matrix_size, "heads": args.heads}
    group = {"PCFD": "unitary", "OPCFD": "orthogonal", "RPCFD": "restricted"}.get(name, "unitary")
    if name in DERIVATIVE_MODELS:
        kwargs.update(group="unitary", normalize_directions=True, bound_scales=True)
    if name == "FD-Jet-1":
        kwargs["finite_difference_step"] = args.finite_difference_step
    return name, kwargs, group


def stream_seed(base, repeat, environment_index, stream):
    """Preserve the recorded environment-keyed stream construction."""
    return int(np.random.SeedSequence([base, repeat, environment_index, stream]).generate_state(1)[0])


def seeds_for_repeat(base, repeat, environment):
    environment_key = int(config_fingerprint(environment.config())[:8], 16)
    return {name: stream_seed(base, repeat, environment_key, i) for i, name in enumerate(STREAM_NAMES)}


def source_hashes(root):
    paths = list(root.glob("*.py"))
    for folder in ("models", "environments", "experiments"):
        paths += list((root / folder).glob("*.py"))
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def run_config(args, settings, environment, repeat, specification, seeds, sources):
    name, kwargs, group = specification
    learning_rate = args.learning_rate if args.learning_rate is not None else MODELS[name].default_learning_rate
    return {
        "experiment": "two_sample", "protocol_version": 3,
        "model": name, "model_kwargs": kwargs, "group": group,
        "environment": environment.config(), "repeat": repeat,
        "seeds": seeds, "protocol": asdict(settings), "learning_rate": learning_rate,
        "checkpoint_selection": "maximum validation_score", "source_sha256": sources,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "device": str(args.device),
                     "torch_threads": torch.get_num_threads()},
    }


def run_one(args, settings, specification, train, validation, test, config, store):
    name, kwargs, group = specification
    process, seeds = config["environment"], config["seeds"]
    label = (f"ou_{process['angular_velocity']}_repeat={config['repeat']:03d}_{name}"
             f"_{group}_k={kwargs['matrix_size']}_heads={kwargs['heads']}")
    with store.transaction(config, label) as folder:
        if folder is None:
            print(f"Skipping completed {label}", flush=True)
            return store.lookup(config)
        print(label, flush=True)
        torch.manual_seed(seeds["initialization"])
        model = create_model(name, **kwargs)
        logged = []

        def on_step(row):
            logged.append(row)
            write_csv(folder / "training.csv", logged)

        _, training_seconds = fit_model(
            model, *train, settings, args.device, seeds["training"], config["learning_rate"],
            on_step=on_step, progress=not args.quiet,
            validation_p=validation[0], validation_q=validation[1])
        checkpoint_config = {**config, "best_step": model.best_step,
                             "best_validation_score": model.best_validation_score}
        save_checkpoint(folder / "model.pt", model, name, kwargs, checkpoint_config)
        synchronize(args.device)
        start = time.perf_counter()
        rates, trials = permutation_tests(model, *test, settings, args.device, seeds["testing"],
                                         progress=not args.quiet)
        synchronize(args.device)
        testing_seconds = time.perf_counter() - start
        write_csv(folder / "trials.csv", trials)
        summary = {
            "experiment": "two_sample", "model": name, "repeat": config["repeat"], **rates,
            "environment": process["name"], "angular_velocity": process["angular_velocity"],
            "mean_reversion": process["mean_reversion"], "horizon": process["horizon"],
            "dimension": process["dimension"], "increments": process["increments"],
            "matrix_size": kwargs["matrix_size"], "heads": kwargs["heads"], "group": group,
            **asdict(settings), "training_steps": settings.steps,
            "learning_rate": config["learning_rate"],
            "normalize_directions": kwargs.get("normalize_directions", False),
            "bound_scales": kwargs.get("bound_scales", False),
            "scale_upper_bound": 0.9 if name in DERIVATIVE_MODELS else None,
            "initial_scale": 0.5 if name in DERIVATIVE_MODELS else None,
            "finite_difference_step": kwargs.get("finite_difference_step"),
            "best_step": model.best_step, "best_validation_score": model.best_validation_score,
            "opt_time": training_seconds, "test_time": testing_seconds,
            "fingerprint": config_fingerprint(config),
            "run_directory": folder.relative_to(store.root).as_posix(),
        }
        store.complete(folder, config, summary, ["training.csv", "trials.csv", "model.pt"])
        print(f"  power={rates['power']:.3f}; type-I error={rates['type1_error']:.3f}", flush=True)
        return summary


def main(argv=None):
    args = parse_args(argv)
    settings = Settings(**{field.name: getattr(args, field.name) for field in fields(Settings)})
    args.device = select_device(args.device)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    args.output_dir = args.output_dir.resolve()
    store = RunStore(args.output_dir)
    environment = make_environment(args)
    specifications = [model_specification(args, name, environment.input_size) for name in args.models]
    sources = source_hashes(ROOT)
    document = {
        "format_version": 3,
        "arguments": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                      for key, value in vars(args).items()},
        "protocol": asdict(settings), "source_sha256": sources,
        "checkpoint_selection": "Independent validation after every update; largest standardized mean-separation score.",
        "test_rule": "Observed statistic strictly exceeds the (1-alpha) permutation quantile.",
        "type1_error": "Two disjoint Q samples from the held-out Q pool.",
        "timing": "opt_time includes fitting and validation, excludes logging callbacks; test_time includes feature caching.",
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    write_json(args.output_dir / "invocations" / f"{timestamp}.json", document)
    if not (args.output_dir / "config.json").exists():
        write_json(args.output_dir / "config.json", document)
    rows = []
    for repeat in range(1, args.repeats + 1):
        seeds = seeds_for_repeat(args.seed, repeat, environment)
        pending = []
        for specification in specifications:
            config = run_config(args, settings, environment, repeat, specification, seeds, sources)
            saved = store.lookup(config)
            if saved is None:
                pending.append((specification, config))
            else:
                print(f"Skipping completed {saved['run_directory']}", flush=True)
                rows.append(saved)
        if not pending:
            continue
        print(f"Generating independent OU pools (repeat {repeat})...", flush=True)
        train = environment.sample_pair(settings.train_size, seeds["train_data"])
        validation = environment.sample_pair(settings.validation_size, seeds["validation_data"])
        test = environment.sample_pair(settings.test_pool_size, seeds["test_data"])
        for specification, config in pending:
            rows.append(run_one(args, settings, specification, train, validation, test, config, store))
            store.write_index()
    store.write_index()
    write_csv(args.output_dir / "invocations" / f"{timestamp}_results.csv", rows)
    print(f"Results: {(args.output_dir / 'results.csv').resolve()}", flush=True)


if __name__ == "__main__":
    main()
