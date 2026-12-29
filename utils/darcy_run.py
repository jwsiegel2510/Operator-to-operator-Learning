"""Progress reporting and persistent files shared by the Darcy training scripts."""

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from zipfile import ZipFile

import torch


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    """Rate-limit both console output and transfers of running metrics from the GPU."""

    def __init__(self, label, total, enabled, *, initial=0, validation_batches=0,
                 validation_seconds=None):
        self.label = label
        self.total = total
        self.enabled = enabled
        self.initial = initial
        self.validation_batches = validation_batches
        self.validation_seconds = validation_seconds
        self.start = self.last = monotonic()
        self.update(initial)

    def update(self, done, totals=None, samples=0):
        if not self.enabled:
            return
        now = monotonic()
        if done not in (self.initial, self.initial + 1, self.total) and now - self.last < 5:
            return
        self.last = now
        filled = 20 * done // self.total
        bar = "#" * filled + "-" * (20 - filled)
        line = f"{self.label} [{bar}] {done}/{self.total} ({done / self.total:.0%})"
        if totals is not None:
            l2, h1 = (torch.stack([totals["l2"], totals["h1"]]) / samples).tolist()
            line += f" L2={l2:.5g} H1={h1:.5g}"
        if done > self.initial:
            seconds_per_item = (now - self.start) / (done - self.initial)
            remaining = (self.total - done) * seconds_per_item
            # Until we have timed validation once, approximate it using train throughput.
            remaining += (self.validation_batches * seconds_per_item
                          if self.validation_seconds is None else self.validation_seconds)
            line += f" ETA {duration(remaining)}"
        print(f"\r{line:<110}", end="\n" if done == self.total else "", flush=True)


@contextmanager
def atomic_output(path):
    """Keep the previous file intact until its replacement has been closed."""
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False).encode())


def save_checkpoint(path, state):
    with atomic_output(path) as stream:
        torch.save(state, stream)


def dataset_id(data_dir, pattern="darcy_chunk_*.pt"):
    """Identify torch.save chunks by their ZIP metadata without rereading tensor data."""
    digest = hashlib.sha256()
    for path in sorted(Path(data_dir).glob(pattern)):
        with ZipFile(path) as archive:
            entries = [(item.filename, item.file_size, item.CRC) for item in archive.infolist()]
        # torch.save normally writes CRCs. Fall back to mtime if checksumming was disabled.
        stamp = path.stat().st_mtime_ns if not any(crc for _, _, crc in entries) else None
        digest.update(json.dumps([path.name, entries, stamp]).encode())
    return digest.hexdigest()


def normalization_cache_path(directory, dataset, train_ids):
    key = json.dumps(["darcy-v1", dataset, sorted(train_ids)]).encode()
    return Path(directory) / f"normalization-{hashlib.sha256(key).hexdigest()}.json"


def load_statistics(path, coefficient_channels):
    """Ignore damaged or incomplete cache entries. Never use them as model inputs."""
    try:
        stats = json.loads(path.read_text())
        if not isinstance(stats, dict):
            return {}
        for field, values in stats.items():
            channels = coefficient_channels if field == "a" else 1
            for name in ("mean", "std"):
                numbers = values[name]
                if len(numbers) != channels or not all(math.isfinite(x) for x in numbers):
                    return {}
            if min(values["std"]) <= 0:
                return {}
        return stats
    except (OSError, ValueError, TypeError, KeyError):
        return {}
