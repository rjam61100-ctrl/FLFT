"""Tests for Config-Projected architecture swap casters and modules."""

import torch

from flft.swap import (
    AttentionSpec,
    GatedSSMBlock,
    GQAAttention,
    LinearAttention,
    SameTypeAttentionCaster,
    cast_attention_module,
)


def test_same_type_gqa_copy_preserves_output() -> None:
    torch.manual_seed(42)
    spec = AttentionSpec(
        arch_type="gqa",
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
    )
    src = GQAAttention(spec)
    dst = cast_attention_module(src, "gqa")

    x = torch.randn(2, 10, 64)
    y_src = src(x)
    y_dst = dst(x)
    assert torch.allclose(y_src, y_dst, atol=1e-6)


def test_mha_to_gqa_head_compression() -> None:
    spec = AttentionSpec(
        arch_type="mha",
        hidden_size=64,
        num_heads=4,
        num_kv_heads=4,
        head_dim=16,
    )
    src = GQAAttention(spec)
    caster = SameTypeAttentionCaster(target_arch="gqa", target_kv_heads=2)
    dst = caster.cast(src, spec)

    assert isinstance(dst, GQAAttention)
    assert dst.num_kv_heads == 2
    x = torch.randn(2, 8, 64)
    assert dst(x).shape == x.shape


def test_heterogeneous_swap_to_linear_attention_and_ssm() -> None:
    spec = AttentionSpec(
        arch_type="gqa",
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
    )
    src = GQAAttention(spec)
    x = torch.randn(2, 12, 64)
    mask = torch.ones(2, 12, dtype=torch.long)

    lin = cast_attention_module(src, "linear_attention")
    assert isinstance(lin, LinearAttention)
    assert torch.allclose(lin.q_proj.weight, src.q_proj.weight)
    assert lin(x, attention_mask=mask).shape == x.shape

    ssm = cast_attention_module(src, "gated_ssm")
    assert isinstance(ssm, GatedSSMBlock)
    assert ssm(x, attention_mask=mask).shape == x.shape
