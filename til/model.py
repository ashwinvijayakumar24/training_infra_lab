"""A GPT-2-shaped decoder-only transformer. One code path for every size in MODEL_SIZES.

Pre-norm blocks, learned position embeddings, and the output layer tied to the token
embedding, as in GPT-2, so the parameter counts match the published ones (124M, 355M,
774M, 1558M) and the memory arithmetic in docs/PREDICTIONS.md can be checked against them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelSize:
    n_layer: int
    n_head: int
    d_model: int
    ctx: int
    vocab: int = 50257


MODEL_SIZES: dict[str, ModelSize] = {
    "tiny": ModelSize(2, 2, 64, 64, vocab=512),  # CPU tests only
    "30m": ModelSize(6, 6, 384, 512),
    "gpt2": ModelSize(12, 12, 768, 1024),
    "gpt2-medium": ModelSize(24, 16, 1024, 1024),
    "gpt2-large": ModelSize(36, 20, 1280, 1024),
    "gpt2-xl": ModelSize(48, 25, 1600, 1024),
}


class Block(nn.Module):
    def __init__(self, size: ModelSize, dropout: float):
        super().__init__()
        d = size.d_model
        self.n_head = size.n_head
        self.manual_attn = False  # set by build_model(manual_attn=True)
        self.dropout = dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp_in = nn.Linear(d, 4 * d)
        self.mlp_out = nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_head, d // self.n_head).permute(2, 0, 3, 1, 4)
        if self.manual_attn:
            # Written out with matmul and softmax. Slower, but every operation here is
            # repeatable on a GPU; the fused routine below is not (docs/FINDINGS.md F1.9).
            w = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
            mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            w = F.softmax(w.masked_fill(mask, float("-inf")), dim=-1)
            a = F.dropout(w, self.dropout, self.training) @ v
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        a = self.attn_out(a.transpose(1, 2).reshape(b, t, d))
        x = x + F.dropout(a, self.dropout, self.training)
        m = self.mlp_out(F.gelu(self.mlp_in(self.ln2(x)), approximate="tanh"))
        return x + F.dropout(m, self.dropout, self.training)


class GPT(nn.Module):
    def __init__(self, size: ModelSize, dropout: float = 0.0):
        super().__init__()
        self.size = size
        self.dropout = dropout
        self.wte = nn.Embedding(size.vocab, size.d_model)
        self.wpe = nn.Embedding(size.ctx, size.d_model)
        self.blocks = nn.ModuleList(Block(size, dropout) for _ in range(size.n_layer))
        self.ln_f = nn.LayerNorm(size.d_model)
        self.apply(self._init)
        for block in self.blocks:  # GPT-2: scale down the layers that write into the residual stream
            for layer in (block.attn_out, block.mlp_out):
                nn.init.normal_(layer.weight, std=0.02 / (2 * size.n_layer) ** 0.5)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        """Returns the mean cross-entropy loss if ``targets`` is given, else the logits."""
        t = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(t, device=idx.device))
        x = F.dropout(x, self.dropout, self.training)
        for block in self.blocks:
            x = block(x)
        logits = F.linear(self.ln_f(x), self.wte.weight)  # tied output layer
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), targets.reshape(-1))

    def param_counts(self) -> dict:
        """Counts used by the memory predictions: total, one block, and the root group
        (everything outside the blocks: the two embeddings and the final LayerNorm)."""
        total = sum(p.numel() for p in self.parameters())
        block = sum(p.numel() for p in self.blocks[0].parameters())
        return {"total": total, "block": block, "root": total - block * len(self.blocks)}


def build_model(name: str, dropout: float = 0.0, manual_attn: bool = False) -> GPT:
    model = GPT(MODEL_SIZES[name], dropout)
    for module in model.modules():
        if isinstance(module, Block):
            module.manual_attn = manual_attn
    return model
