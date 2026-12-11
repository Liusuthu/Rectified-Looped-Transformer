"""Token-weighted perplexity on a packed GPT-2 token stream."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CORPORA = ("pile_test", "fineweb_edu_8192", "openwebtext_val")


@torch.inference_mode()
def score_corpus(model, path, *, num_loops, batch_size=8, window_size=1024):
    """Score every token except the first, including a short final window."""
    path = Path(path)
    if batch_size < 1 or window_size < 1:
        raise ValueError("batch_size and window_size must be positive")
    if path.stat().st_size < 4 or path.stat().st_size % 2:
        raise ValueError(f"{path} must contain at least two little-endian uint16 tokens")
    ids = np.memmap(path, dtype="<u2", mode="r")
    n_targets = len(ids) - 1
    n_windows = (n_targets + window_size - 1) // window_size
    device = next(model.parameters()).device
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    for first in range(0, n_windows, batch_size):
        indices = range(first, min(first + batch_size, n_windows))
        length = min(window_size, n_targets - first * window_size)
        # Causal masking makes the input padding invisible to scored positions.
        inputs = np.zeros((len(indices), length), dtype=np.int64)
        targets = np.full_like(inputs, -100)
        for row, index in enumerate(indices):
            start = index * window_size
            tokens = ids[start : start + length + 1]
            size = len(tokens) - 1
            inputs[row, :size] = tokens[:-1]
            targets[row, :size] = tokens[1:]
        targets = torch.from_numpy(targets).to(device)
        hidden = model.final_hidden(torch.from_numpy(inputs).to(device), num_loops=num_loops)
        # Limit the temporary (batch, time, vocabulary) allocation.
        for pos in range(0, length, 128):
            logits = model.lm_head(hidden[:, pos : pos + 128]).float()
            nll = F.cross_entropy(
                logits.flatten(0, 1), targets[:, pos : pos + 128].reshape(-1),
                ignore_index=-100, reduction="none",
            )
            total_nll += nll.sum(dtype=torch.float64)
    ce = total_nll.item() / n_targets
    if not math.isfinite(ce):
        raise FloatingPointError(f"Non-finite cross-entropy on {path}")
    return {"windows": n_windows, "tokens": n_targets, "cross_entropy": ce, "ppl": math.exp(ce)}
