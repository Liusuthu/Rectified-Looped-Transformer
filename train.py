"""Train a fixed-depth RLT or SLT on a prepared next-token dataset."""

import argparse
import fcntl
import math
import os
import random
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from rlt.checkpoint import capture_rng_state, read_checkpoint, restore_rng_state, save_checkpoint
from rlt.config import load_config
from rlt.data import ResumableRankSampler, ensure_order, load_split
from rlt.model import LoopedTransformer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/278m.json")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feedback", choices=("rlt", "slt"))
    parser.add_argument("--num-loops", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int, help="Stop and save latest.pt at this step, keeping the validation schedule")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Continue from latest.pt in --output-dir")
    return parser.parse_args()


def autocast(device, dtype):
    if dtype == "float32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


@torch.no_grad()
def validation_loss(model, loader, device, dtype):
    """Final-output CE at the training depth, weighted by the number of tokens."""
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for ids, targets in loader:
        ids = ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device, dtype):
            loss = model(ids, targets, final_only=True)
        valid = targets.ne(-1).sum()
        totals[0] += loss.double() * valid
        totals[1] += valid
    if dist.is_initialized():
        dist.all_reduce(totals)
    model.train()
    result = (totals[0] / totals[1]).item()
    if not math.isfinite(result):
        raise FloatingPointError("Validation cross-entropy is non-finite")
    return result


def make_optimizer(model, config, device):
    # Embeddings and projection matrices receive weight decay. Biases and
    # one-dimensional normalization weights do not.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(config.beta1, config.beta2), fused=device.type == "cuda",
    )


@contextmanager
def primary_io(rank, world):
    """Complete rank-zero filesystem work before other ranks read the result."""
    error = [None]
    try:
        yield rank == 0
    except Exception as exc:
        if rank != 0 or world == 1:
            raise
        error[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(error[0])


def link_best(output):
    # latest.pt is replaced atomically, so the best link retains its own inode.
    temp = output / ".best.pt.tmp"
    temp.unlink(missing_ok=True)
    latest, best = output / "latest.pt", output / "best.pt"
    if best.exists() and latest.samefile(best):
        return
    os.link(latest, temp)
    os.replace(temp, best)


def train(args, device, rank, world):
    model_config, config = load_config(args.config)
    final_validation_step = config.max_steps
    if args.feedback is not None:
        model_config = replace(model_config, feedback=args.feedback)
    if args.num_loops is not None:
        model_config = replace(model_config, num_loops=args.num_loops)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if args.max_steps is not None:
        config = replace(config, max_steps=args.max_steps)
    if config.global_batch_size % (world * config.batch_size):
        raise ValueError("global_batch_size must be divisible by world_size * batch_size")
    accumulation = config.global_batch_size // (world * config.batch_size)
    output = args.output_dir
    latest = output / "latest.pt"
    saved = read_checkpoint(latest) if args.resume else None
    step = saved["step"] if saved is not None else 0
    if saved is not None:
        training = asdict(config)
        for name in ("max_steps", "log_interval", "num_workers"):
            training.pop(name)
        if (saved["model_config"] != asdict(model_config) or saved["world_size"] != world
                or any(saved["training_config"].get(k) != v for k, v in training.items())):
            raise ValueError("The model, training recipe, or world size differs from the checkpoint")
        if step > config.max_steps:
            raise ValueError("Checkpoint step exceeds max_steps")

    random.seed(config.seed + rank)
    np.random.seed(config.seed + rank)
    torch.manual_seed(config.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data, val_data, signature = load_split(args.data_dir, model_config.block_size)
    if saved is not None and signature != saved["data_signature"]:
        raise ValueError("Training or validation data differs from the checkpoint")
    order_path = output / "data_order.npy"
    with primary_io(rank, world) as primary:
        if primary:
            ensure_order(order_path, train_data, config.data_seed)
            if saved is not None and step == saved["best_step"]:
                link_best(output)
    train_data.order_path = str(order_path)
    sampler = ResumableRankSampler(
        len(train_data), config.batch_size, rank, world,
        start_microbatch=step * accumulation, microbatches=(config.max_steps - step) * accumulation,
    )
    if config.eval_samples > len(val_data):
        raise ValueError(f"eval_samples={config.eval_samples} exceeds {len(val_data)} validation windows")
    val_ids = np.random.default_rng(config.val_seed).choice(len(val_data), config.eval_samples, replace=False)
    loader_options = dict(
        batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0, generator=torch.Generator().manual_seed(98765 + rank),
    )
    train_loader = DataLoader(train_data, sampler=sampler, **loader_options)
    val_loader = DataLoader(Subset(val_data, val_ids[rank::world].tolist()), **loader_options)

    raw_model = LoopedTransformer(model_config).to(device)
    optimizer = make_optimizer(raw_model, config, device)
    if saved is not None:
        raw_model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    model = raw_model
    if world > 1:
        model = DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == "cuda" else None)

    def checkpoint_run():
        rng = capture_rng_state()
        states = [rng]
        if world > 1:
            states = [None] * world
            dist.all_gather_object(states, rng)
        with primary_io(rank, world) as primary:
            if primary:
                save_checkpoint(latest, {
                    "model": raw_model.state_dict(), "model_config": asdict(model_config),
                    "optimizer": optimizer.state_dict(), "training_config": asdict(config),
                    "step": step, "best_loss": best_loss, "best_step": best_step,
                    "world_size": world, "rng_states": states, "data_signature": signature,
                })
                if best_step == step:
                    link_best(output)

    if saved is not None:
        best_loss, best_step = saved["best_loss"], saved["best_step"]
        restore_rng_state(saved["rng_states"][rank])
        del saved
    else:
        best_loss = validation_loss(raw_model, val_loader, device, config.dtype)
        best_step = 0
        checkpoint_run()
        if rank == 0:
            print(f"step=0 val_ce={best_loss:.5f}", flush=True)
    if rank == 0:
        print(f"feedback={model_config.feedback} loops={model_config.num_loops} world_size={world} "
              f"tokens/update={config.global_batch_size * model_config.block_size:,}", flush=True)

    iterator = iter(train_loader)
    optimizer.zero_grad(set_to_none=True)
    while step < config.max_steps:
        lr = config.lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        step_loss = torch.zeros((), device=device)
        for micro in range(accumulation):
            ids, targets = next(iterator)
            ids = ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            sync = model.no_sync() if world > 1 and micro + 1 < accumulation else nullcontext()
            with sync:
                with autocast(device, config.dtype):
                    loss = model(ids, targets)
                step_loss += loss.detach() / accumulation
                (loss / accumulation).backward()
        torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % config.log_interval == 0 or step == config.max_steps:
            if world > 1:
                dist.all_reduce(step_loss)
            if rank == 0:
                print(f"step={step} loss={step_loss.item() / world:.5f} lr={lr:.6g}", flush=True)
        if step % config.eval_interval != 0 and step != final_validation_step:
            if step == config.max_steps:
                checkpoint_run()
            continue

        # Use the unwrapped model since validation shards may have unequal lengths.
        val_loss = validation_loss(raw_model, val_loader, device, config.dtype)
        if val_loss < best_loss:
            best_loss, best_step = val_loss, step
        checkpoint_run()
        if rank == 0:
            print(f"step={step} val_ce={val_loss:.5f} best_ce={best_loss:.5f}", flush=True)


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    with ExitStack() as stack:
        if world > 1:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=30))
            stack.callback(dist.destroy_process_group)
        with primary_io(rank, world) as primary:
            if primary:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                lock = stack.enter_context((args.output_dir / ".train.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not args.resume and any((args.output_dir / name).exists() for name in ("latest.pt", "best.pt")):
                    raise FileExistsError("Output already contains checkpoints; use --resume or another --output-dir")
        train(args, device, rank, world)


if __name__ == "__main__":
    main()
