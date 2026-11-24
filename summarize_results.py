"""Summarize independent experiment repetitions using only the standard library."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics


MODEL_ORDER = (
    "PCFD", "OPCFD", "RPCFD", "Jet-1", "Jet-2", "FD-Jet-1",
    "MS-1", "MS-2", "MS-3",
)
COMMON_SETTINGS = (
    "experiment", "environment", "angular_velocity", "mean_reversion", "horizon",
    "dimension", "input_size", "increments", "matrix_size", "heads", "train_size",
    "validation_size", "test_pool_size", "training_steps", "steps", "batch_size",
    "feature_batch_size", "test_size", "num_tests", "num_permutations", "alpha",
)
MODEL_SETTINGS = (
    "learning_rate", "group", "normalize_directions", "bound_scales",
    "finite_difference_step", "scale_lower_bound", "scale_upper_bound", "initial_scale",
)
SEED_COLUMNS = tuple(
    "seed_" + name for name in (
        "train_data", "validation_data", "test_data", "initialization", "training", "testing"
    )
)
SUMMARY_COLUMNS = (
    "model", "repetitions", "learning_rate", "tests_per_fit", "total_tests_per_comparison",
    "power_mean", "power_sd", "type1_error_mean", "type1_error_sd",
    "power_mean_percent", "power_sd_percent", "type1_error_mean_percent",
    "type1_error_sd_percent",
)


def _number(value: str, name: str) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} must be a number, received {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_integer(value: str, name: str) -> int:
    result = _number(value, name)
    if result < 1 or not result.is_integer():
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def _canonical(value: str | None):
    """Compare values consistently across ordinary CSV formatting differences."""
    text = "" if value is None else value.strip()
    if text.lower() in ("true", "false"):
        return text.lower()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return text
    return value if math.isfinite(value) else text


def _check_settings(rows, names, context):
    for name in names:
        if not any(name in row for row in rows):
            continue
        values = {_canonical(row.get(name)) for row in rows}
        if len(values) > 1:
            raise ValueError(
                f"Mixed {name} values in {context}. Summarize one experimental setup at a time."
            )


def summarize(rows: list[dict[str, str]]) -> list[dict]:
    """Aggregate per-fit frequencies; SD is the sample SD across fitted critics.

    Duplicate model/repetition pairs, unequal repetition sets, and inconsistent
    recorded settings are rejected instead of silently pooling different runs.
    """
    if not rows:
        raise ValueError("The input CSV contains no result rows")
    required = {"model", "repeat", "power", "type1_error"}
    grouped = defaultdict(list)
    seen = set()
    for index, row in enumerate(rows, start=2):
        if any(row.get(name) in (None, "") for name in required):
            raise ValueError(f"CSV row {index} needs model, repeat, power, and type1_error")
        if row["model"] not in MODEL_ORDER:
            raise ValueError(f"Unknown model in row {index}: {row['model']!r}")
        repeat = _positive_integer(row["repeat"], "repeat")
        key = row["model"], repeat
        if key in seen:
            raise ValueError(
                f"Duplicate model/repeat pair: {key[0]}, repetition {key[1]}. "
                "Select one setup before aggregating."
            )
        seen.add(key)
        for name in ("power", "type1_error"):
            value = _number(row[name], name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be a fraction between 0 and 1")
            if row.get("num_tests"):
                count = _positive_integer(row["num_tests"], "num_tests")
                if not math.isclose(value * count, round(value * count), abs_tol=1e-7):
                    raise ValueError(f"{name} is inconsistent with num_tests in CSV row {index}")
        grouped[row["model"]].append(row)

    _check_settings(rows, COMMON_SETTINGS, "the input CSV")
    repeat_sets = {
        frozenset(_positive_integer(row["repeat"], "repeat") for row in values)
        for values in grouped.values()
    }
    if len(repeat_sets) != 1:
        raise ValueError("Models have different repetition sets; complete or filter the runs first")
    for repeat in next(iter(repeat_sets)):
        matching = [row for row in rows if _positive_integer(row["repeat"], "repeat") == repeat]
        _check_settings(matching, SEED_COLUMNS, f"repetition {repeat}")

    summaries = []
    for model in MODEL_ORDER:
        if model not in grouped:
            continue
        values = grouped[model]
        _check_settings(values, MODEL_SETTINGS, model)
        power = [_number(row["power"], "power") for row in values]
        type1 = [_number(row["type1_error"], "type1_error") for row in values]
        size = len(values)
        tests = _positive_integer(values[0]["num_tests"], "num_tests") if values[0].get("num_tests") else ""
        result = {
            "model": model,
            "repetitions": size,
            "learning_rate": values[0].get("learning_rate", ""),
            "tests_per_fit": tests,
            "total_tests_per_comparison": tests * size if tests else "",
            "power_mean": statistics.mean(power),
            "power_sd": statistics.stdev(power) if size > 1 else None,
            "type1_error_mean": statistics.mean(type1),
            "type1_error_sd": statistics.stdev(type1) if size > 1 else None,
        }
        for name in ("power_mean", "power_sd", "type1_error_mean", "type1_error_sd"):
            result[name + "_percent"] = result[name] * 100 if result[name] is not None else None
        summaries.append(result)
    return summaries


def format_markdown(summaries: list[dict]) -> str:
    def estimate(row, prefix):
        mean = row[prefix + "_mean_percent"]
        sd = row[prefix + "_sd_percent"]
        return f"{mean:.1f} ± {sd:.1f}" if sd is not None else f"{mean:.1f} (SD unavailable)"

    lines = [
        "| Model | Repetitions | Learning rate | Power (%) | Type I error (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['model']} | {row['repetitions']} | {row['learning_rate']} | "
            f"{estimate(row, 'power')} | {estimate(row, 'type1_error')} |"
        )
    lines.extend([
        "",
        "Entries are mean ± sample standard deviation across complete repetitions.",
        "The standard deviation is not a standard error or a confidence interval.",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "reference_results" / "per_run.csv",
        help="Per-run CSV, either recorded reference results or the runner's results.csv.",
    )
    parser.add_argument("--output", type=Path, help="Also write unrounded summary statistics to CSV.")
    args = parser.parse_args(argv)
    try:
        with args.input.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        summaries = summarize(rows)
        if args.output:
            if args.output.resolve() == args.input.resolve():
                raise ValueError("The summary output must differ from the per-run input")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
                writer.writeheader()
                writer.writerows(summaries)
        print(format_markdown(summaries))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
