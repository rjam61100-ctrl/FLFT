"""Config-Projected Architecture Swap exports."""

from flft.swap.caster import (
    AttentionToGatedSSMCaster,
    AttentionToLinearCaster,
    CasterRegistry,
    ModuleCaster,
    SameTypeAttentionCaster,
    cast_attention_module,
    default_registry,
)
from flft.swap.modules import GatedSSMBlock, GQAAttention, LinearAttention
from flft.swap.spec import AttentionSpec

__all__ = [
    "AttentionSpec",
    "AttentionToGatedSSMCaster",
    "AttentionToLinearCaster",
    "CasterRegistry",
    "GatedSSMBlock",
    "GQAAttention",
    "LinearAttention",
    "ModuleCaster",
    "SameTypeAttentionCaster",
    "cast_attention_module",
    "default_registry",
]
