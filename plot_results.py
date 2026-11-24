"""Plot per-repetition power and type I error with mean and sample SD."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from summarize_results import summarize


def plot_results(rows, summaries, output_dir):
    """Save PNG and PDF versions of both figures after summary validation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nominal = float(rows[0].get("alpha") or 0.05)
    if not math.isfinite(nominal) or not 0 < nominal < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    paths = []
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    settings = (
        ("power", "Power (%)", "ou_feature_power", "#176B87"),
        ("type1_error", "Type I error (%)", "ou_null_calibration", "#8A3656"),
    )
    for metric, ylabel, filename, color in settings:
        fig, ax = plt.subplots(figsize=(9, 4.7))
        extents = [0.0]
        for index, result in enumerate(summaries):
            samples = sorted(
                (row for row in rows if row["model"] == result["model"]),
                key=lambda row: int(float(row["repeat"])),
            )
            values = [100 * float(row[metric]) for row in samples]
            count = len(values)
            offsets = [0.0] if count == 1 else [0.24 * i / (count - 1) - 0.12 for i in range(count)]
            ax.scatter(
                [index + offset for offset in offsets], values,
                s=30, color="#777777", alpha=0.75, edgecolors="white", linewidths=0.4, zorder=3,
            )
            mean = result[metric + "_mean_percent"]
            sd = result[metric + "_sd_percent"]
            if sd is not None:
                ax.errorbar(
                    index, mean, yerr=sd, fmt="D", markersize=6, color=color,
                    ecolor=color, capsize=4, linewidth=1.8, zorder=4,
                )
                extents.extend((mean - sd, mean + sd))
            else:
                ax.plot(index, mean, marker="D", markersize=6, color=color, zorder=4)
            extents.extend(values)

        handles = [
            Line2D([], [], color="#777777", marker="o", linestyle="none", markersize=5,
                   label="Complete repetition"),
            Line2D([], [], color=color, marker="D", linestyle="none", markersize=6,
                   label="Mean ± sample SD"),
        ]
        if metric == "type1_error":
            ax.axhline(100 * nominal, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
            handles.append(Line2D([], [], color="#444444", linestyle="--", label=f"Nominal level ({100 * nominal:g}%)"))
            extents.append(100 * nominal)
            padding = max(1.0, 0.08 * (max(extents) - min(extents)))
            ax.set_ylim(min(extents) - padding, max(15.0, max(extents) + padding))
        else:
            # SD bars are descriptive and may extend outside the frequency range.
            ax.set_ylim(min(0.0, min(extents) - 2), max(100.0, max(extents) + 2))
        ax.set_xticks(range(len(summaries)), [row["model"] for row in summaries])
        ax.set_xlim(-0.5, len(summaries) - 0.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        fig.legend(handles=handles, loc="upper center", ncol=len(handles),
                   bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=9)
        fig.text(
            0.5, 0.02,
            "Bars show sample standard deviations across repetitions, not confidence intervals."
            if len(samples) > 1 else "One repetition: sample standard deviations are unavailable.",
            ha="center", fontsize=9, color="#555555",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.92))
        for extension in ("png", "pdf"):
            path = output_dir / f"{filename}.{extension}"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "reference_results" / "per_run.csv",
        help="Per-run CSV with model, repeat, power, and type1_error columns.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/figures"),
        help="Directory for ou_feature_power and ou_null_calibration, each as PNG and PDF.",
    )
    args = parser.parse_args(argv)
    try:
        with args.input.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        summaries = summarize(rows)
        paths = plot_results(rows, summaries, args.output_dir)
    except ImportError:
        parser.error("Plotting requires: python -m pip install -r requirements-plot.txt")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
