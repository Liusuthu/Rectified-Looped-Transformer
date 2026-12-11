"""Rectified Looped Transformer and its direct-feedback baseline."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig, positive_int


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.dropout = config.dropout

    def forward(self, x):
        batch, length, width = x.shape
        shape = (batch, length, self.n_head, width // self.n_head)
        q, k, v = (part.reshape(shape).transpose(1, 2) for part in self.c_attn(x).chunk(3, dim=-1))
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_dropout(self.c_proj(attended))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.intermediate_dim, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(config.intermediate_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class TransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm_1 = nn.RMSNorm(config.n_embd, eps=config.rms_norm_eps, elementwise_affine=False)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = nn.RMSNorm(config.n_embd, eps=config.rms_norm_eps, elementwise_affine=False)
        self.mlp = MLP(config)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.n_embd, 4 * config.n_embd))

    def forward(self, x, condition):
        attn_gate, mlp_gate, attn_scale, mlp_scale = self.adaLN_modulation(condition).unsqueeze(1).chunk(4, dim=-1)
        x = x + attn_gate * self.attn(self.norm_1(x) * (1 + attn_scale))
        return x + mlp_gate * self.mlp(self.norm_2(x) * (1 + mlp_scale))


class SharedBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList(TransformerLayer(config) for _ in range(config.n_layer))

    def forward(self, x, condition):
        for layer in self.blocks:
            x = layer(x, condition)
        return x


class TimestepEmbedder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        angles = t[:, None] * frequencies.to(t.device)
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class LoopedTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # Module and parameter names also identify tensors in the released weights.
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "wpe": nn.Embedding(config.block_size, config.n_embd),
            "drop": nn.Dropout(config.dropout),
            "h": SharedBlock(config),
            "norm_f": nn.RMSNorm(config.n_embd, eps=config.rms_norm_eps),
        })
        self.time_embedder = TimestepEmbedder(config.n_embd)
        self.dt_embedder = TimestepEmbedder(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _run(self, input_ids, num_loops, targets=None, final_only=False):
        count = positive_int(num_loops, "num_loops")
        if input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= self.config.block_size:
            raise ValueError("input_ids must be [batch, sequence] with 1 <= sequence <= block_size")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.transformer.drop(self.transformer.wte(input_ids) + self.transformer.wpe(positions))
        loss = None
        for k in range(count):
            # Construct nominal times in FP32, including under BF16 autocast.
            t = torch.full((input_ids.shape[0],), k / count, dtype=torch.float32, device=x.device)
            dt = torch.full_like(t, 1 / count)
            condition = self.time_embedder(t) + self.dt_embedder(dt)
            h = self.transformer.h(x, condition)
            if targets is not None and (not final_only or k + 1 == count):
                ce = self._mean_ce(h, targets)
                term = ce if final_only else ce * (1 / count)
                loss = term if loss is None else loss + term
            if k + 1 < count:
                x = h if self.config.feedback == "slt" else x + (h - x) / (count - k)
        return h, loss

    def final_hidden(self, input_ids, num_loops=None):
        """Normalized final block output at every token, before vocabulary projection."""
        count = self.config.num_loops if num_loops is None else num_loops
        h, _ = self._run(input_ids, count)
        return self.transformer.norm_f(h)

    def _ce_sum(self, hidden, targets):
        logits = self.lm_head(self.transformer.norm_f(hidden))
        return F.cross_entropy(logits.float(), targets, ignore_index=-1, reduction="sum")

    def _mean_ce(self, h, targets):
        # Project one token chunk at a time; the eight-loop loss would otherwise
        # retain eight sequence-length-by-vocabulary tensors for backpropagation.
        h = h.reshape(-1, h.shape[-1])
        targets = targets.reshape(-1)
        total = h.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), self.config.ce_chunk_size):
            end = start + self.config.ce_chunk_size
            if self.config.checkpoint_ce and torch.is_grad_enabled():
                ce = checkpoint(self._ce_sum, h[start:end], targets[start:end], use_reentrant=False)
            else:
                ce = self._ce_sum(h[start:end], targets[start:end])
            total = total + ce
        return total / targets.ne(-1).sum().clamp_min(1)

    def forward(self, input_ids, targets=None, *, num_loops=None, final_only=False):
        """Return sequence logits or, with targets, a scalar FP32 next-token loss.

        The training objective gives equal weight to each block prediction h.
        Set final_only=True with targets to score just the final prediction.
        """
        if targets is None:
            return self.lm_head(self.final_hidden(input_ids, num_loops))
        if targets.shape != input_ids.shape:
            raise ValueError("targets must match input_ids in shape")
        count = self.config.num_loops if num_loops is None else num_loops
        _, loss = self._run(input_ids, count, targets, final_only)
        return loss
