"""Shared generation, recovery and chunk checks for Darcy and Calderón."""

import json
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from filelock import FileLock

from utils.darcy_run import save_checkpoint, write_json


def add_generation_arguments(parser):
    parser.add_argument("--seed", type=int, default=0, help="Dataset seed, shared by all tasks")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N (visible GPU index)")
    parser.add_argument("--resume", action="store_true", help="Validate and reuse completed chunks")
    parser.add_argument("--shard-index", type=int, default=0, help="Zero-based worker index")
    parser.add_argument("--num-shards", type=int, default=1, help="Workers sharing the global chunk list")


@contextmanager
def _solver_device(device):
    from examples.data_gen.darcy_solver_2d import gpu_available

    if device in (None, "auto"):
        device = "cuda" if gpu_available() else "cpu"
    if device == "cpu":
        yield "cpu"
        return
    if device != "cuda" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    if not gpu_available():
        raise RuntimeError("CUDA generation requires CuPy and a visible CUDA device")
    import cupy
    index = int(device[5:]) if device != "cuda" else cupy.cuda.runtime.getDevice()
    if index >= cupy.cuda.runtime.getDeviceCount():
        raise ValueError(f"CUDA device {index} is outside the visible GPU set")
    with cupy.cuda.Device(index):
        print(f"Using CuPy on visible CUDA device {index}", flush=True)
        yield "cuda"


def _chunk_name(problem, start, end):
    return f"{problem}_chunk_{start:06d}_{end:06d}.pt"


def _validate_chunk(path, chunk, problem, metadata, start, end, *, check_values=False):
    if chunk.get("metadata") != metadata or (chunk.get("operator_start"), chunk.get("operator_end")) != (start, end):
        raise ValueError(f"Incompatible metadata or operator range in {path}")
    n = end - start
    if problem == "darcy":
        g, m = metadata["a_grid"], metadata["f_grid"]
        a = (n, 3, g, g) if metadata["coefficient_type"] == "tensor" else (n, g, g)
        pairs = (n, metadata["no_of_examples"], m, m)
        shapes = dict(a=a, f=pairs, u=pairs)
    else:
        m = metadata["boundary_grid"]
        shapes = dict(a=(n, m + 2, m + 2))
        if metadata["storage"] == "matrix":
            shapes["dtn"] = (n, m, m)
        else:
            shapes["d"] = shapes["n"] = (n, metadata["no_of_examples"], m)
    for field, shape in shapes.items():
        value = chunk.get(field)
        if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != torch.float32:
            raise ValueError(f"Expected float32 {field} of shape {shape} in {path}")
        if check_values and not all(np.isfinite(op).all() for op in value.numpy()):
            raise ValueError(f"Nonfinite {field} in {path}")


def _check_resume(path, problem, metadata, start, end):
    # torch.load with mmap alone does not check the tensor payloads' ZIP CRCs.
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Failed ZIP checksum")
        chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _validate_chunk(path, chunk, problem, metadata, start, end, check_values=True)
    except Exception as error:
        raise ValueError(f"Cannot resume from {path}. Inspect it and move a damaged chunk "
                         f"out of the dataset before retrying. {error}") from error


def generate_chunks(problem, output_dir, metadata, chunk_size, make_fields, *,
                    device, resume, shard_index, num_shards):
    """Assign whole chunks round-robin. Each task writes only its own global ranges."""
    total = metadata["no_of_operators"]
    if not 0 <= shard_index < num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    if num_shards > (total + chunk_size - 1) // chunk_size:
        raise ValueError("num-shards exceeds the number of chunks. Reduce chunk-size or use fewer tasks.")
    directory = Path(output_dir)
    metadata = dict(metadata, chunk_size=chunk_size, format_version=1)
    manifest = directory / f"{problem}_generation.json"
    starts = range(0, total, chunk_size)
    paths = [directory / _chunk_name(problem, start, min(start + chunk_size, total)) for start in starts]
    assigned = paths[shard_index::num_shards]
    with _solver_device(device) as backend:
        print(f"{problem} on {backend}, shard {shard_index}/{num_shards}, {len(assigned)} chunks", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        # A common manifest pins the requested dataset before any worker starts solving.
        locks = directory / ".generation-locks"
        locks.mkdir(exist_ok=True)
        with FileLock(locks / f"{problem}.lock", timeout=60):
            existing = set(directory.glob(f"{problem}_chunk_*.pt"))
            unexpected = existing.difference(paths)
            if not resume and (existing.intersection(assigned) or unexpected):
                raise FileExistsError(f"Chunks already exist in {directory}. Use --resume or a new directory.")
            if unexpected:
                raise ValueError(f"Unexpected or overlapping {problem} chunks in {directory}")
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if previous != metadata:
                    changed = sorted(k for k in previous.keys() | metadata.keys()
                                     if previous.get(k) != metadata.get(k))
                    raise ValueError(f"Incompatible generation settings in {manifest}: {', '.join(changed)}")
            elif existing:
                raise ValueError(f"Missing {manifest}. Cannot resume unverified chunks.")
            else:
                write_json(manifest, metadata)

        for start, path in zip(starts[shard_index::num_shards], assigned):
            end = min(start + chunk_size, total)
            # Prevent two submissions of the same task from replacing one another.
            with FileLock(locks / f"{path.name}.lock", timeout=0):
                if path.exists():
                    if not resume:
                        raise FileExistsError(f"{path} already exists. Use --resume or a new directory.")
                    _check_resume(path, problem, metadata, start, end)
                    print(f"Reusing {path}", flush=True)
                    continue
                fields = make_fields(start, end, backend)
                chunk = dict(operator_start=start, operator_end=end, metadata=metadata, **fields)
                _validate_chunk(path, chunk, problem, metadata, start, end, check_values=True)
                save_checkpoint(path, chunk)
                print(f"Saved {path} " + " ".join(f"{k}={tuple(v.shape)}" for k, v in fields.items()), flush=True)
                del fields, chunk
    return assigned


def load_chunks(directory, problem):
    """Check complete coverage before training, including copies of just the .pt files."""
    directory = Path(directory)
    manifest = directory / f"{problem}_generation.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else None
    paths = sorted(directory.glob(f"{problem}_chunk_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No {problem}_chunk_*.pt files found in {directory}")
    for i, path in enumerate(paths):
        chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if i == 0 and metadata is None:
            metadata = chunk.get("metadata")
        if chunk.get("metadata") != metadata:
            raise ValueError(f"Inconsistent {problem} metadata in {path}")
        if metadata and "format_version" in metadata:
            size, total = metadata["chunk_size"], metadata["no_of_operators"]
            if i == 0:
                expected = {_chunk_name(problem, s, min(s + size, total)) for s in range(0, total, size)}
                if {p.name for p in paths} != expected:
                    raise ValueError(f"Incomplete {problem} dataset or unexpected chunks in {directory}")
            start = chunk["operator_start"]
            end = min(start + size, total)
            if path.name != _chunk_name(problem, start, end):
                raise ValueError(f"Incorrect operator range in {path}")
            _validate_chunk(path, chunk, problem, metadata, start, end)
        yield path, chunk
