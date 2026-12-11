"""Evaluate a local checkpoint or a published RLT/SLT model at one or more loop depths."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from filelock import FileLock, Timeout

from rlt.checkpoint import load_model
from rlt.data import file_sha256, write_json
from rlt.perplexity import CORPORA, score_corpus
from rlt.tasks import TASKS, macro_accuracy, score_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="Training checkpoint (.pt), local Hub directory, or Hub model ID")
    parser.add_argument("--revision", help="Hub model revision")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Output directory of prepare_eval_data.py")
    parser.add_argument("--loops", nargs="+", type=int,
                        help="Inference depths (defaults to the checkpoint's training depth)")
    parser.add_argument("--suite", choices=("all", "ppl", "tasks"), default="all")
    parser.add_argument("--corpora", choices=CORPORA, nargs="+", default=CORPORA)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--batch-size", type=int, default=8, help="Windows per perplexity batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"),
                        help="Defaults to bfloat16 on CUDA, float32 elsewhere")
    parser.add_argument("--output", type=Path, help="Save after each corpus or task and resume interrupted runs")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.loops and min(args.loops) < 1):
        parser.error("Loop counts and batch size must be positive")
    corpora = tuple(dict.fromkeys(args.corpora)) if args.suite != "tasks" else ()
    tasks = tuple(dict.fromkeys(args.tasks)) if args.suite != "ppl" else ()
    corpus_paths = {key: args.data_dir / "corpora" / (key + ".bin") for key in corpora}
    task_paths = {key: args.data_dir / "tasks" / (key + ".parquet") for key in tasks}
    for path in (*corpus_paths.values(), *task_paths.values()):
        if not path.is_file():
            parser.error(f"Missing {path}. Prepare this split with scripts/prepare_eval_data.py")

    if args.output is None:
        evaluate(args, corpus_paths, task_paths)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(args.output) + ".lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        parser.error(f"Another evaluation is writing to {args.output}")
    try:
        evaluate(args, corpus_paths, task_paths)
    finally:
        lock.release()


def resume_results(output, result, settings, paths):
    """Reuse only completed measurements from an interrupted run with the same inputs."""
    progress = {"settings": settings, "input_hashes": {}}
    if output.is_file() and output.stat().st_size:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if "in_progress" in previous:
            progress = previous["in_progress"]
            if (progress["settings"] != settings
                    or any(previous[key] != result[key] for key in result if key != "depths")):
                raise ValueError(f"Evaluation settings differ from {output}. Use a different --output path.")
            for name, digest in progress["input_hashes"].items():
                if file_sha256(paths[name]) != digest:
                    raise ValueError(f"Completed input {name} has changed. Use a different --output path.")
            return previous
    result["in_progress"] = progress
    return result


def evaluate(args, corpus_paths, task_paths):
    device = torch.device(args.device)
    dtype = args.dtype or ("bfloat16" if device.type == "cuda" else "float32")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.model, device="cpu", revision=args.revision)
    window_size = min(1024, model.config.block_size)
    depths = tuple(dict.fromkeys(args.loops or [model.config.num_loops]))
    result = {
        "model": args.model, "revision": args.revision, "dtype": dtype, "window_size": window_size,
        "training_loops": model.config.num_loops, "depths": {},
    }
    if args.output:
        model_hash = hashlib.sha256(json.dumps(asdict(model.config), sort_keys=True).encode())
        for parameter in model.parameters():
            model_hash.update(parameter.detach().contiguous().view(torch.uint8).numpy())
        settings = {
            "weights": model_hash.hexdigest(), "device": device.type, "batch_size": args.batch_size,
            "depths": sorted(depths), "corpora": sorted(corpus_paths), "tasks": sorted(task_paths),
        }
        paths = {p.name: p for p in (*corpus_paths.values(), *task_paths.values())}
        result = resume_results(args.output, result, settings, paths)
    model = model.to(device=device, dtype=getattr(torch, dtype)).eval()

    def save_measurement(path):
        if args.output:
            hashes = result["in_progress"]["input_hashes"]
            if path.name not in hashes:
                hashes[path.name] = file_sha256(path)
            write_json(args.output, result)

    for depth in depths:
        entry = result["depths"].setdefault(str(depth), {"corpora": {}, "tasks": {}})
        for key, path in corpus_paths.items():
            if key in entry["corpora"]:
                continue
            values = score_corpus(model, path, num_loops=depth, batch_size=args.batch_size,
                                  window_size=window_size)
            entry["corpora"][key] = values
            save_measurement(path)
            print(f"K={depth}  {key}  PPL {values['ppl']:.4f}", flush=True)
        for key, path in task_paths.items():
            if key in entry["tasks"]:
                continue
            values = score_task(model, path, key, num_loops=depth, max_length=window_size)
            entry["tasks"][key] = values
            save_measurement(path)
            print(f"K={depth}  {key}  {values['metric']} {values['accuracy']:.2%}", flush=True)
        if set(task_paths) == set(TASKS):
            scores = {key: row["accuracy"] for key, row in entry["tasks"].items()}
            entry["macro_10_task_accuracy"] = macro_accuracy(scores)
            print(f"K={depth}  ten-task average {entry['macro_10_task_accuracy']:.2%}", flush=True)
    if args.output:
        del result["in_progress"]
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
