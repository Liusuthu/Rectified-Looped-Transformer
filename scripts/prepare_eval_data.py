"""Prepare the fixed perplexity corpora and zero-shot splits used in the RLT paper."""

import argparse
import itertools
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import tiktoken

from rlt.data import file_sha256

# Resulting raw files contain little-endian uint16 GPT-2 token IDs.
CORPUS_HASHES = {
    "pile_test": "3507e7b3350889cb6d4921b41774e1c0f0b2e63748302d7880dfc696243e8f5a",
    "fineweb_edu_8192": "fc640ee6e87c28990f216b552fc8833c702c8fb477351e47483bddf2406d2fc2",
    "openwebtext_val": "009ecdd6da34f1ae915ff1f0f3aeb0416b02f2252356505b32ce44166dd5cfcc",
}

# Each entry pins the source Parquet file and its SHA256 from the original evaluation.
TASK_FILES = {
    "copa": (
        "aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646",
        "copa/validation-00000-of-00001.parquet",
        "247a7f586c5cc706eb18a15ad20f1a5b543b9c7af0df4161df138a25edc95d67",
    ),
    "hellaswag": (
        "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation-00000-of-00001.parquet",
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    ),
    "lambada_openai": (
        "EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4",
        "default/test/default.parquet",
        "99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7",
    ),
    "openbookqa": (
        "allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454",
        "main/test-00000-of-00001.parquet",
        "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
    ),
    "piqa": (
        "baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        "piqa_validation.parquet",
        "2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3",
    ),
    "race": (
        "EleutherAI/race", "66ca2e6374282f5e35b11559e87185db911a6900",
        "high/test-00000-of-00001.parquet",
        "b07da27f803881229a3208563c6b034b12b3ab5fc6f51140ad9a3825ee6949ef",
    ),
    "sciq": (
        "allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815",
        "data/test-00000-of-00001.parquet",
        "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
    ),
    "arc_easy": (
        "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/test-00000-of-00001.parquet",
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
    "arc_challenge": (
        "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
    "social_iqa": (
        "lighteval/siqa", "54c6a1f8cb6daf4f5abf24a601852612fb35eb25",
        "data/validation-00000-of-00001-90bb85eab85fcfa8.parquet",
        "c31b6e7af3b75319f5c9f6b8971d2aa4626e4670f2c96eecbd86d17720f24c14",
    ),
    "winogrande": (
        "allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "winogrande_xl/validation-00000-of-00001.parquet",
        "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
    ),
}


def download(repo, revision, filename):
    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=filename))


def pile_documents():
    source = download("EleutherAI/pile_val_test", "05b327037e6301f256d8df32193756edc4c8e3bd", "test.jsonl")
    with source.open("rb") as raw:
        for line in raw:
            yield json.loads(line)["text"]


def fineweb_documents():
    path = download("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
                    "sample/350BT/000_00000.parquet")
    batches = pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=256)
    texts = (text for batch in batches for text in batch.column(0).to_pylist() if text)
    yield from itertools.islice(texts, 8192)


def openwebtext_documents():
    # The published OpenWebText preparation splits 0.05% of 8,013,769 documents with seed 2357.
    # Restore that permutation's order after gathering the selected rows in one pass per shard.
    n_rows = 8_013_769
    selection = np.random.default_rng(2357).permutation(n_rows)[:4007].copy()
    sorted_rows = np.sort(selection)
    found = {}
    offset = 0
    for shard in range(80):
        filename = f"plain_text/train-{shard:05d}-of-00080.parquet"
        path = download("Skylion007/openwebtext", "79d93d786212f7344586290adb811d4ae6a1762c", filename)
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            lo, hi = sorted_rows.searchsorted([offset, end])
            if lo < hi:
                texts = parquet.read_row_group(group, columns=["text"]).column(0)
                for idx in sorted_rows[lo:hi]:
                    found[idx] = texts[int(idx - offset)].as_py()
            offset = end
    if offset != n_rows:
        raise ValueError(f"Unexpected OpenWebText train split size: {offset}")
    for idx in selection:
        yield found[idx]


def prepare_file(path, expected, write):
    """Publish only complete, hash-matched files; a failed rebuild preserves the previous file."""
    if path.is_file() and file_sha256(path) == expected:
        print(f"Ready: {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        write(temporary)
        actual = file_sha256(temporary)
        if actual != expected:
            raise ValueError(f"{path.name}: SHA256 {actual}; expected {expected}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Prepared: {path}", flush=True)


def prepare_corpus(name, destination, openwebtext_bin):
    if name == "openwebtext_val" and openwebtext_bin:
        shutil.copyfile(openwebtext_bin, destination)
        return
    encoding = tiktoken.get_encoding("gpt2")
    documents = {
        "pile_test": pile_documents,
        "fineweb_edu_8192": fineweb_documents,
        "openwebtext_val": openwebtext_documents,
    }[name]()
    with destination.open("wb", buffering=8 << 20) as out:
        for text in documents:
            ids = encoding.encode_ordinary(text)
            ids.append(encoding.eot_token)
            out.write(np.asarray(ids, dtype="<u2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpora", nargs="+", choices=tuple(CORPUS_HASHES))
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASK_FILES))
    parser.add_argument("--openwebtext-bin", type=Path,
                        help="Use an existing matching OpenWebText val.bin instead of downloading its 80 source shards")
    args = parser.parse_args()
    corpora, tasks = args.corpora or [], args.tasks or []
    if not corpora and not tasks:
        corpora, tasks = tuple(CORPUS_HASHES), tuple(TASK_FILES)
    for name in corpora:
        target = args.output_dir / "corpora" / (name + ".bin")
        prepare_file(target, CORPUS_HASHES[name],
                     lambda dest: prepare_corpus(name, dest, args.openwebtext_bin))
    for name in tasks:
        repo, revision, filename, expected_hash = TASK_FILES[name]
        target = args.output_dir / "tasks" / (name + ".parquet")
        prepare_file(target, expected_hash, lambda dest: shutil.copyfile(download(repo, revision, filename), dest))


if __name__ == "__main__":
    main()
