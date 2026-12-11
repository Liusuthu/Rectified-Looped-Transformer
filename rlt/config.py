"""Configuration for the shared model and the fixed-depth training recipe."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class ModelConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 3
    n_head: int = 32
    n_embd: int = 2048
    intermediate_dim: int = 5120
    dropout: float = 0.0
    bias: bool = False
    num_loops: int = 8
    feedback: str = "rlt"
    rms_norm_eps: float = 1.1920928955078125e-7
    ce_chunk_size: int = 2048
    checkpoint_ce: bool = True

    def __post_init__(self):
        for name in ("block_size", "vocab_size", "n_layer", "n_head", "n_embd",
                     "intermediate_dim", "num_loops", "ce_chunk_size"):
            positive_int(getattr(self, name), name)
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.feedback not in ("rlt", "slt"):
            raise ValueError("feedback must be 'rlt' or 'slt'")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 6
    global_batch_size: int = 480
    max_steps: int = 14000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 4000
    decay_steps: int = 14000
    weight_decay: float = 0.2
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 3407
    data_seed: int = 1337
    val_seed: int = 20260929
    eval_samples: int = 1200
    eval_interval: int = 500
    log_interval: int = 10
    num_workers: int = 0
    dtype: str = "bfloat16"

    def __post_init__(self):
        for name in ("batch_size", "global_batch_size", "max_steps", "decay_steps",
                     "eval_samples", "eval_interval", "log_interval"):
            positive_int(getattr(self, name), name)
        if self.num_workers < 0 or not 0 <= self.warmup_steps < self.decay_steps:
            raise ValueError("Require num_workers >= 0 and 0 <= warmup_steps < decay_steps")
        if not 0 <= self.min_lr <= self.learning_rate or not math.isfinite(self.learning_rate):
            raise ValueError("Require 0 <= min_lr <= learning_rate, both finite")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("AdamW betas must be in [0, 1)")
        if not 0 <= self.weight_decay < math.inf or not 0 <= self.grad_clip < math.inf:
            raise ValueError("weight_decay and grad_clip must be finite and nonnegative")
        if self.dtype not in ("float32", "bfloat16"):
            raise ValueError("dtype must be float32 or bfloat16")

    def lr_at(self, step):
        """LR for the update after `step` completed optimizer steps."""
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / (self.warmup_steps + 1)
        if step >= self.decay_steps:
            return self.min_lr
        fraction = (step - self.warmup_steps) / (self.decay_steps - self.warmup_steps)
        return self.min_lr + 0.5 * (1 + math.cos(math.pi * fraction)) * (self.learning_rate - self.min_lr)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(config) != {"model", "training"}:
        raise ValueError("The JSON configuration requires 'model' and 'training' sections")
    return ModelConfig(**config["model"]), TrainingConfig(**config["training"])
