"""Load training and validation windows and shuffle the training windows using a fixed seed."""

import bisect
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def merge_ranges(ranges):
    """Merge overlapping or adjacent half-open intervals."""
    merged = []
    for start, end in sorted(ranges):
        if start >= end:
            raise ValueError("Expected a nonempty half-open interval")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], int(end))
        else:
            merged.append([int(start), int(end)])
    return merged


def allowed_windows(num_tokens, block_size, exclusions=()):
    """Window i reads [i*B, i*B+B+1), including its last target token."""
    if block_size < 1 or num_tokens < 1:
        raise ValueError("Token count and block size must be positive")
    count = (num_tokens - 1) // block_size
    forbidden = []
    for start, end in exclusions:
        if not 0 <= start < end <= num_tokens:
            raise ValueError("Excluded range extends outside the token file")
        first = max(0, (start + block_size - 1) // block_size - 1)
        stop = min(count, (end + block_size - 1) // block_size)
        if first < stop:
            forbidden.append((first, stop))
    allowed = []
    cursor = 0
    for first, stop in merge_ranges(forbidden):
        if cursor < first:
            allowed.append((cursor, first))
        cursor = stop
    if cursor < count:
        allowed.append((cursor, count))
    return allowed


class TokenWindows(Dataset):
    """Map compact indices to disjoint training inputs and shifted targets."""

    def __init__(self, path, block_size, exclusions=(), order_path=None):
        self.path = Path(path)
        self.block_size = block_size
        size = self.path.stat().st_size
        if size % 2:
            raise ValueError(f"Odd byte count in uint16 token file {self.path}")
        self.ranges = allowed_windows(size // 2, block_size, exclusions)
        self.ends = np.cumsum([end - start for start, end in self.ranges]).tolist()
        if not self.ends:
            raise ValueError(f"No complete context windows in {self.path}")
        self.order_path = order_path
        self._tokens = self._order = None

    def __len__(self):
        return self.ends[-1]

    def token_start(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.order_path is not None:
            if self._order is None:
                self._order = np.load(self.order_path, mmap_mode="r", allow_pickle=False)
                if self._order.shape != (len(self),):
                    raise ValueError("Permutation length differs from the number of windows")
            index = int(self._order[index])
            if not 0 <= index < len(self):
                raise ValueError("Permutation references a nonexistent window")
        segment = bisect.bisect_right(self.ends, index)
        previous = self.ends[segment - 1] if segment else 0
        return (self.ranges[segment][0] + index - previous) * self.block_size

    def __getitem__(self, index):
        start = self.token_start(index)
        if self._tokens is None:
            self._tokens = np.memmap(self.path, mode="r", dtype="<u2")
        window = self._tokens[start : start + self.block_size + 1].astype(np.int64)
        return torch.from_numpy(window[:-1]), torch.from_numpy(window[1:])


class ResumableRankSampler(Sampler):
    """Shard consecutive global microbatches across ranks in a single epoch."""

    def __init__(self, size, batch, rank, world, start_microbatch, microbatches):
        if batch < 1 or not 0 <= rank < world or min(start_microbatch, microbatches) < 0:
            raise ValueError("Invalid global microbatch layout")
        if (start_microbatch + microbatches) * batch * world > size:
            raise ValueError("Training budget exceeds the number of shuffled windows")
        self.batch, self.rank, self.world = batch, rank, world
        self.start, self.microbatches = start_microbatch, microbatches

    def __iter__(self):
        for microbatch in range(self.start, self.start + self.microbatches):
            start = (microbatch * self.world + self.rank) * self.batch
            yield from range(start, start + self.batch)

    def __len__(self):
        return self.microbatches * self.batch


def write_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def ensure_order(path, dataset, seed):
    """Build the same NumPy shuffle as training. Call once on rank zero."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".json")
    spec = {"windows": len(dataset), "seed": seed}
    dtype = np.uint32 if len(dataset) < 2**32 else np.uint64
    if path.exists():
        if not metadata.exists():
            raise ValueError(f"Missing permutation metadata: {metadata}")
        record = json.loads(metadata.read_text())
        if record.get("settings") != spec or record.get("sha256") != file_sha256(path):
            raise ValueError(f"Permutation settings or contents have changed: {path}")
        order = np.load(path, mmap_mode="r", allow_pickle=False)
        if order.shape != (len(dataset),) or order.dtype != dtype:
            raise ValueError(f"Invalid permutation file: {path}")
        return
    order = np.arange(len(dataset), dtype=dtype)
    np.random.default_rng(seed).shuffle(order)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, order, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    write_json(metadata, {"settings": spec, "sha256": file_sha256(temporary)})
    temporary.replace(path)


def source_fingerprint(path):
    """Path-independent size and sample digest for a large uint16 stream."""
    size = path.stat().st_size
    if size <= 64 << 20:
        return file_sha256(path)
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    chunk_size = 64 * 1024
    with path.open("rb") as stream:
        for position in sorted({0, size // 2, max(0, size - chunk_size)}):
            stream.seek(position)
            digest.update(stream.read(chunk_size))
    return digest.hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(data_dir, block_size):
    """Load a prepared holdout, or independent train.bin and val.bin files."""
    directory = Path(data_dir)
    train_path = directory / "train.bin"
    val_path = directory / "val.bin"
    manifest_path = directory / "manifest.json"
    fingerprint = source_fingerprint(train_path)
    exclusions = []
    if train_path.samefile(val_path):
        raise ValueError("Training and validation streams must be distinct")
    validation_hash = file_sha256(val_path)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (manifest["source_tokens"] * 2 != train_path.stat().st_size
                or fingerprint != manifest["source_fingerprint"]
                or validation_hash != manifest["validation_sha256"]):
            raise ValueError("Token data differs from the holdout manifest")
        exclusions = manifest["excluded_token_ranges"]
    identity = [fingerprint, validation_hash, block_size, exclusions]
    signature = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return TokenWindows(train_path, block_size, exclusions), TokenWindows(val_path, block_size), signature
