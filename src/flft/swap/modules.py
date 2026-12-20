"""Attention module implementations compatible with Config-Projected Swap."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from flft.swap.spec import AttentionSpec


class GQAAttention(nn.Module):
    """Multi-Head / Grouped-Query Attention with explicit ``AttentionSpec``."""

    def __init__(self, spec: AttentionSpec) -> None:
        super().__init__()
        self.spec = spec
        self.arch_type = spec.arch_type
        self.hidden_size = spec.hidden_size
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.rope_theta = spec.rope_theta
        self.dropout = spec.dropout
        self.causal = spec.causal

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=spec.bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=spec.bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=spec.bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=spec.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            repeat_factor = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if self.causal:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=hidden_states.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)

        if attention_mask is not None:
            # Supports (B, T) binary mask where 1=keep, 0=mask.
            if attention_mask.dim() == 2:
                key_mask = (attention_mask == 0).view(bsz, 1, 1, seq_len)
                scores = scores.masked_fill(key_mask, torch.finfo(scores.dtype).min)

        probs = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            probs = F.dropout(probs, p=self.dropout)

        out = torch.matmul(probs, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class LinearAttention(nn.Module):
    """Causal / bidirectional linear-complexity kernel attention (ELU+1 feature map).

    Designed as a drop-in swap target for ``GQAAttention`` preserving
    ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` weight semantics.
    """

    def __init__(self, spec: AttentionSpec, eps: float = 1e-6) -> None:
        super().__init__()
        self.spec = spec.with_arch("linear_attention")
        self.arch_type = "linear_attention"
        self.hidden_size = spec.hidden_size
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.causal = spec.causal
        self.eps = eps

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=spec.bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=spec.bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=spec.bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=spec.bias)
        self.gate = nn.Parameter(torch.zeros(self.num_heads))

    @staticmethod
    def _feature_map(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self._feature_map(
            self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        )
        k = self._feature_map(
            self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            repeat_factor = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        if attention_mask is not None and attention_mask.dim() == 2:
            m = attention_mask.view(bsz, 1, seq_len, 1).to(k.dtype)
            k = k * m
            v = v * m

        if self.causal:
            # Linear-time causal prefix sum: O(T * D^2) instead of O(T^2 * D).
            kv = torch.einsum("bhnd,bhne->bhnde", k, v)
            kv_cumsum = torch.cumsum(kv, dim=2)
            k_cumsum = torch.cumsum(k, dim=2)
            num = torch.einsum("bhnd,bhnde->bhne", q, kv_cumsum)
            den = torch.einsum("bhnd,bhnd->bhn", q, k_cumsum).unsqueeze(-1).clamp(min=self.eps)
            out = num / den
        else:
            kv = torch.einsum("bhnd,bhne->bhde", k, v)
            k_sum = k.sum(dim=2)
            num = torch.einsum("bhnd,bhde->bhne", q, kv)
            den = torch.einsum("bhnd,bhd->bhn", q, k_sum).unsqueeze(-1).clamp(min=self.eps)
            out = num / den

        # Learnable per-head residual gate initialized to sigmoid(0)=0.5 -> scaled softly.
        out = out * (1.0 + torch.tanh(self.gate).view(1, self.num_heads, 1, 1))
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class GatedSSMBlock(nn.Module):
    """Lightweight gated linear recurrent / state-space style attention drop-in."""

    def __init__(self, spec: AttentionSpec) -> None:
        super().__init__()
        self.spec = spec.with_arch("gated_ssm")
        self.arch_type = "gated_ssm"
        self.hidden_size = spec.hidden_size
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.causal = spec.causal

        self.in_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=spec.bias)
        self.gate_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=spec.bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=spec.bias)
        # Learnable decay factor in (0, 1) via sigmoid.
        self.decay_logit = nn.Parameter(torch.full((self.hidden_size,), 1.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        x = self.in_proj(hidden_states)
        g = torch.sigmoid(self.gate_proj(hidden_states))
        if attention_mask is not None and attention_mask.dim() == 2:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        decay = torch.sigmoid(self.decay_logit).view(1, dim)
        state = torch.zeros(bsz, dim, device=hidden_states.device, dtype=hidden_states.dtype)
        outputs = []
        for t in range(seq_len):
            state = decay * state + (1.0 - decay) * x[:, t, :]
            outputs.append(state * g[:, t, :])
        y = torch.stack(outputs, dim=1)
        return self.o_proj(y)
