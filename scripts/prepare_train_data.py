"""Encode The Pile in repository shard order and hold out complete documents."""

import argparse
import errno
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from filelock import FileLock

from rlt.data import file_sha256, merge_ranges, source_fingerprint, write_json


DATASET = "EleutherAI/the_pile_deduplicated"
REVISION = "fcbfcfde4222cbb1acd1d33bad0be250ee14b1bb"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
TOKENIZER_SHA256 = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
PAPER_TOKEN_COUNT = 231_524_872_505
PAPER_VALIDATION_SHA256 = "f668e992b6ac9d0628e77948ac152265b4929b5839496c16daf5079242baf867"
EOS = 50256


def encode_shard(path, tokenizer, stream):
    import pyarrow.parquet as parquet

    for batch in parquet.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
        texts = [text for text in batch.column(0).to_pylist() if text]
        for encoded in tokenizer.encode_batch(texts, add_special_tokens=False):
            stream.write(np.asarray([*encoded.ids, EOS], dtype="<u2").tobytes())


def encode_pile(output):
    """On restart, truncate the unfinished stream to the last committed shard."""
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    token_file = hf_hub_download("openai-community/gpt2", "tokenizer.json", revision=TOKENIZER_REVISION)
    if file_sha256(token_file) != TOKENIZER_SHA256:
        raise ValueError("GPT-2 tokenizer differs from the paper tokenizer")
    tokenizer = Tokenizer.from_file(token_file)
    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    shards = sorted(name for name in files if name.startswith("data/train-") and name.endswith(".parquet"))
    if len(shards) != 1650:
        raise ValueError(f"Expected 1,650 Pile shards at {REVISION}, found {len(shards)}")

    partial = output / "train.bin.partial"
    progress = output / "encoding.json"
    next_shard, num_bytes = 0, 0
    if progress.exists():
        record = json.loads(progress.read_text())
        if record["revision"] != REVISION:
            raise ValueError("An incomplete encoding uses another dataset revision")
        next_shard, num_bytes = record["next_shard"], record["bytes"]
    if num_bytes and (not partial.exists() or partial.stat().st_size < num_bytes):
        raise ValueError("Incomplete token file is shorter than its committed shard offset")

    with tempfile.TemporaryDirectory(dir=output) as scratch, partial.open("ab") as stream:
        stream.truncate(num_bytes)
        stream.seek(0, os.SEEK_END)
        for index in range(next_shard, len(shards)):
            path = hf_hub_download(
                DATASET, shards[index], repo_type="dataset", revision=REVISION, local_dir=scratch
            )
            encode_shard(path, tokenizer, stream)
            stream.flush()
            os.fsync(stream.fileno())
            write_json(progress, {"revision": REVISION, "next_shard": index + 1, "bytes": stream.tell()})
            Path(path).unlink()
            print(f"Encoded {index + 1}/{len(shards)} shards", flush=True)
    if partial.stat().st_size != 2 * PAPER_TOKEN_COUNT:
        raise ValueError("Final token count differs from the pinned Pile training stream")
    partial.replace(output / "train.bin")
    progress.unlink(missing_ok=True)


def document_start(tokens, anchor):
    cursor = int(anchor)
    while cursor:
        start = max(0, cursor - 65536)
        ends = np.flatnonzero(tokens[start:cursor] == EOS)
        if len(ends):
            return start + int(ends[-1]) + 1
        cursor = start
    return 0


def document_end(tokens, anchor):
    cursor = int(anchor)
    while cursor < len(tokens):
        end = min(len(tokens), cursor + 65536)
        ends = np.flatnonzero(tokens[cursor:end] == EOS)
        if len(ends):
            return cursor + int(ends[0]) + 1
        cursor = end
    return len(tokens)


def prepare_holdout(output, spans, span_tokens, seed):
    """Expand each sampled span to EOS boundaries, then merge intersecting spans."""
    source = output / "train.bin"
    val = output / "val.bin"
    manifest = output / "manifest.json"
    if not source.stat().st_size or source.stat().st_size % 2:
        raise ValueError("Expected a nonempty little-endian uint16 train.bin")
    spec = {
        "source_tokens": source.stat().st_size // 2,
        "source_fingerprint": source_fingerprint(source),
        "seed": seed,
        "requested_spans": spans,
        "span_tokens": span_tokens,
        "eos_id": EOS,
    }
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if any(existing.get(key) != value for key, value in spec.items()):
            raise ValueError("Existing holdout uses different data or settings; choose a new output directory")
        if val.exists():
            if file_sha256(val) != existing["validation_sha256"]:
                raise ValueError("Existing validation stream failed its checksum")
            return existing
    elif val.exists():
        raise FileExistsError(f"Refusing to overwrite an existing independent validation file: {val}")

    tokens = np.memmap(source, dtype="<u2", mode="r")
    if min(spans, span_tokens) <= 0 or len(tokens) <= 4 * spans * span_tokens:
        raise ValueError("Use positive span sizes covering less than a quarter of the corpus")
    anchors = np.random.default_rng(seed).integers(0, len(tokens) - span_tokens, size=spans)
    ranges = merge_ranges([
        (document_start(tokens, start), document_end(tokens, int(start) + span_tokens - 1))
        for start in anchors
    ])
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for start, end in ranges:
                tokens[start:end].tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        checksum = file_sha256(temporary)
        if (len(tokens), spans, span_tokens, seed) == (PAPER_TOKEN_COUNT, 128, 32768, 20260929):
            if checksum != PAPER_VALIDATION_SHA256:
                raise ValueError("Held-out token checksum differs from the paper split")
        record = {
            **spec, "excluded_token_ranges": ranges, "validation_sha256": checksum,
            "validation_tokens": temporary.stat().st_size // 2,
        }
        # Write the manifest first: after interruption val.bin can safely be rebuilt.
        write_json(manifest, record)
        temporary.replace(val)
    finally:
        temporary.unlink(missing_ok=True)
    return record


def attach_stream(source, destination):
    """Reuse an existing token stream, including across filesystems."""
    source = source.resolve(strict=True)
    if destination.exists():
        if not source.samefile(destination):
            raise FileExistsError(f"{destination} already points to a different token stream")
        return
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        destination.symlink_to(os.path.relpath(source, destination.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Prepared training data directory")
    parser.add_argument("--tokens", type=Path, help="Existing GPT-2 + EOS little-endian uint16 token stream")
    parser.add_argument("--spans", type=int, default=128, help="Number of holdout anchors")
    parser.add_argument("--span-tokens", type=int, default=32768, help="Span length before extending to document boundaries")
    parser.add_argument("--holdout-seed", type=int, default=20260929)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".prepare.lock")):
        if args.tokens is not None:
            attach_stream(args.tokens, args.output / "train.bin")
        elif not (args.output / "train.bin").exists():
            encode_pile(args.output)
        record = prepare_holdout(args.output, args.spans, args.span_tokens, args.holdout_seed)
    print(f"Prepared {record['source_tokens']:,} source tokens and {record['validation_tokens']:,} validation tokens.")


if __name__ == "__main__":
    main()
