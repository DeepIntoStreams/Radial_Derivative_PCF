"""Configuration-aware reuse of complete, intact local experiments."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from filelock import FileLock, Timeout

from .results import write_csv, write_json


def config_fingerprint(config):
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RunStore:
    """Only a valid completion manifest makes a run eligible for reuse.

    Interrupted runs restart from their initial seed. Completed runs are never
    changed, and their data files and weights are checked before they are reused.
    """

    def __init__(self, output_dir):
        self.root = Path(output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = {}
        self.refresh()

    def refresh(self):
        self._index.clear()
        for marker in self.root.glob("runs/*/completed.json"):
            record = self._read_complete(marker.parent)
            if record is not None:
                self._index[record["fingerprint"]] = marker.parent

    def _read_complete(self, folder):
        try:
            marker = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
            if not isinstance(marker, dict) or marker.get("format_version") != 1:
                return None
            if not isinstance(marker.get("files"), dict) or not marker["files"]:
                return None
            for filename, expected in marker["files"].items():
                relative = Path(filename)
                if relative.is_absolute() or ".." in relative.parts:
                    return None
                path = folder / relative
                if not path.is_file() or _digest(path) != expected:
                    return None
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if not isinstance(config, dict) or config_fingerprint(config) != marker["fingerprint"]:
                return None
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                return None
            return {**marker, "summary": summary}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def lookup(self, config):
        key = config_fingerprint(config)
        folder = self._index.get(key)
        if folder is None:
            self.refresh()
            folder = self._index.get(key)
        if folder is None:
            return None
        record = self._read_complete(folder)
        if record is None:
            self._index.pop(key, None)
            return None
        return record["summary"]

    @contextmanager
    def transaction(self, config, label):
        """Claim one experiment; yield None if an intact run already exists."""
        key = config_fingerprint(config)
        if self.lookup(config) is not None:
            yield None
            return
        locks = self.root / ".locks"
        locks.mkdir(exist_ok=True)
        lock = FileLock(locks / f"{key}.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout as error:
            raise RuntimeError(f"Experiment is already running: {label}") from error
        try:
            self.refresh()
            if self.lookup(config) is not None:
                yield None
                return
            folder = self.root / "runs" / f"{label}_{key[:16]}"
            if folder.exists():
                archive = self.root / "incomplete"
                archive.mkdir(exist_ok=True)
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                shutil.move(str(folder), str(archive / f"{folder.name}_{timestamp}"))
            folder.mkdir(parents=True)
            write_json(folder / "config.json", config)
            yield folder
        finally:
            lock.release()

    def complete(self, folder, config, summary, required_files):
        folder = Path(folder)
        write_json(folder / "summary.json", summary)
        filenames = sorted(set(["config.json", "summary.json", *required_files]))
        marker = {"format_version": 1, "fingerprint": config_fingerprint(config),
                  "files": {name: _digest(folder / name) for name in filenames}}
        write_json(folder / "completed.json", marker)
        self._index[marker["fingerprint"]] = folder

    def summaries(self):
        self.refresh()
        records = [self._read_complete(folder) for _, folder in sorted(self._index.items())]
        return [record["summary"] for record in records if record is not None]

    def write_index(self):
        """Rebuild the shared table under a lock from completed experiments."""
        locks = self.root / ".locks"
        locks.mkdir(exist_ok=True)
        with FileLock(locks / "index.lock", timeout=30):
            rows = []
            for summary in self.summaries():
                rows.append(summary)
            if rows:
                columns = list(dict.fromkeys(key for row in rows for key in row))
                write_csv(self.root / "results.csv", rows, columns)
