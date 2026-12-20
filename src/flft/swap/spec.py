"""Canonical attention specification used for Config-Projected architecture swap."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class AttentionSpec:
    """Architecture-agnostic specification extracted from an attention module."""

    arch_type: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float = 10000.0
    dropout: float = 0.0
    causal: bool = True
    bias: bool = False

    def with_arch(self, arch_type: str, **overrides: Any) -> "AttentionSpec":
        return replace(self, arch_type=arch_type, **overrides)

    @classmethod
    def from_module(cls, module: Any) -> "AttentionSpec":
        """Infer an ``AttentionSpec`` from a native FLFT or HF-like attention layer."""
        if hasattr(module, "spec") and isinstance(module.spec, AttentionSpec):
            return module.spec

        hidden_size = getattr(module, "hidden_size", None)
        num_heads = getattr(module, "num_heads", None)
        num_kv_heads = getattr(module, "num_key_value_heads", None) or getattr(
            module, "num_kv_heads", num_heads
        )
        head_dim = getattr(module, "head_dim", None)
        if head_dim is None and hidden_size is not None and num_heads:
            head_dim = hidden_size // num_heads

        if hidden_size is None or num_heads is None or head_dim is None:
            raise TypeError(
                f"Cannot infer AttentionSpec from {type(module).__name__}; "
                "expected hidden_size, num_heads, and head_dim attributes."
            )

        bias = False
        q_proj = getattr(module, "q_proj", None)
        if q_proj is not None and getattr(q_proj, "bias", None) is not None:
            bias = True

        arch_type = getattr(module, "arch_type", "gqa" if num_kv_heads != num_heads else "mha")
        return cls(
            arch_type=str(arch_type),
            hidden_size=int(hidden_size),
            num_heads=int(num_heads),
            num_kv_heads=int(num_kv_heads or num_heads),
            head_dim=int(head_dim),
            rope_theta=float(getattr(module, "rope_theta", 10000.0)),
            dropout=float(getattr(module, "dropout", 0.0)),
            causal=bool(getattr(module, "causal", True)),
            bias=bias,
        )
