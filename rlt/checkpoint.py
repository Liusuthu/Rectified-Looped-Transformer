"""Training checkpoints and native loading of the published Hub weights."""

import codecs
import json
import os
import pickle
import random
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .config import ModelConfig
from .model import LoopedTransformer


def capture_rng_state():
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    # Lists keep the native checkpoint readable with torch.load(weights_only=True).
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def save_checkpoint(path, payload):
    """Publish a completed checkpoint atomically on its destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


class _ArchivedConfig:
    """Inert record used in metadata of the original paper training snapshots."""


def read_checkpoint(path):
    """Read a native training file on CPU without importing archived source code."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except pickle.UnpicklingError:
        # Paper-era checkpoints also pickled a configuration record and NumPy's RNG.
        # Only these legacy data types are needed by the restricted unpickler.
        from numpy.core.multiarray import _reconstruct

        legacy_types = [
            (_ArchivedConfig, "models.odeformer.GPTConfig"),
            (_reconstruct, "numpy._core.multiarray._reconstruct"),
            (_reconstruct, "numpy.core.multiarray._reconstruct"),
            np.dtype, np.ndarray, type(np.dtype(np.uint32)), codecs.encode,
        ]
        with torch.serialization.safe_globals(legacy_types):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _original_config(raw):
    if raw.get("model_type") not in {"odeformer", "looped_transformer"}:
        raise ValueError("Expected a Rectified or Standard Looped Transformer checkpoint")
    if not raw.get("use_time_embedding", True) or not raw.get("use_dt_embedding", True):
        raise ValueError("Checkpoint uses a different loop conditioning scheme")
    feedback = {"ode": "rlt", "direct": "slt"}.get(raw["update_rule"])
    if feedback is None:
        raise ValueError(f"Unsupported feedback rule: {raw['update_rule']}")
    args = {field.name: raw[field.name] for field in fields(ModelConfig) if field.name in raw}
    return ModelConfig(**args, feedback=feedback)


def load_model(source, device="cpu", revision=None):
    """Load a local training checkpoint, an HF-format directory, or a Hub repo ID."""
    path = Path(source).expanduser()
    if path.is_file() and path.suffix != ".safetensors":
        payload = read_checkpoint(path)
        if "model_config" in payload:
            config = ModelConfig(**payload["model_config"])
        else:
            config = _original_config(payload["model_args"])
        state = payload["model"]
    else:
        if path.is_file():
            if path.name != "model.safetensors":
                raise ValueError("Expected model.safetensors alongside config.json")
            path = path.parent
        if not path.is_dir():
            if path.is_absolute() or str(source).startswith(".") or path.suffix in {".pt", ".safetensors"}:
                raise FileNotFoundError(source)
            path = Path(snapshot_download(
                repo_id=str(source), revision=revision,
                allow_patterns=["config.json", "model.safetensors"],
            ))
        config = _original_config(json.loads((path / "config.json").read_text()))
        state = load_file(str(path / "model.safetensors"), device="cpu")
        # The safetensors export stores the tied embedding/output matrix only once.
        state.setdefault("lm_head.weight", state["transformer.wte.weight"])

    model = LoopedTransformer(config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
