"""One output format for every model and environment."""

import csv
import json
import os
from pathlib import Path
import tempfile
import time

import torch


def _replace_with_retry(source, destination):
    """Allow brief Windows file locks without giving up atomic replacement."""
    for attempt in range(8):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            # Readers and sync tools can temporarily deny deletion/replacement.
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(0.05 * 2**attempt)


def _atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    os.close(descriptor)
    try:
        writer(Path(temporary))
        _replace_with_retry(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, document):
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def write_csv(path, rows, columns=None):
    """Write a table without an implicit pandas row index."""
    if columns is None:
        if not rows:
            raise ValueError("Specify columns when writing an empty table")
        columns = list(rows[0])
    def write(temporary):
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    _atomic_write(path, write)


def save_checkpoint(path, model, model_name, model_kwargs, config):
    """Save CPU weights and constructor arguments, without pickling a model."""
    saved = {"format_version": 2, "model_name": model_name,
                "model_kwargs": model_kwargs, "config": config,
                "model_state_dict": {name: value.detach().cpu().clone()
                                     for name, value in model.state_dict().items()}}
    _atomic_write(path, lambda temporary: torch.save(saved, temporary))
