"""Config-Projected Module Caster interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Tuple, Type

import torch
import torch.nn as nn

from flft.swap.modules import GatedSSMBlock, GQAAttention, LinearAttention
from flft.swap.spec import AttentionSpec


class ModuleCaster(ABC):
    """Interface transforming (source module + AttentionSpec) -> target module."""

    @abstractmethod
    def cast(self, src_module: nn.Module, src_spec: AttentionSpec) -> nn.Module:
        """Project source config and weights into a target architecture module."""


def _copy_linear_weights(dst: nn.Linear, src: nn.Linear) -> None:
    """Copy linear weights/bias when shapes match."""
    with torch.no_grad():
        if dst.weight.shape == src.weight.shape:
            dst.weight.copy_(src.weight)
        else:
            # Best-effort truncated/sliced projection for mismatched dimensions.
            out_min = min(dst.weight.shape[0], src.weight.shape[0])
            in_min = min(dst.weight.shape[1], src.weight.shape[1])
            dst.weight.zero_()
            dst.weight[:out_min, :in_min].copy_(src.weight[:out_min, :in_min])

        if dst.bias is not None and src.bias is not None:
            b_min = min(dst.bias.shape[0], src.bias.shape[0])
            dst.bias.zero_()
            dst.bias[:b_min].copy_(src.bias[:b_min])


def _compress_kv_heads(weight: torch.Tensor, src_kv: int, dst_kv: int, head_dim: int) -> torch.Tensor:
    """Group-average KV projection weights when casting MHA -> GQA."""
    if src_kv == dst_kv:
        return weight
    if src_kv % dst_kv != 0:
        raise ValueError(f"Cannot evenly compress {src_kv} KV heads into {dst_kv}")
    group = src_kv // dst_kv
    w = weight.view(dst_kv, group, head_dim, -1)
    return w.mean(dim=1).reshape(dst_kv * head_dim, -1)


class SameTypeAttentionCaster(ModuleCaster):
    """Direct weight-preserving copy for compatible MHA/GQA modules."""

    def __init__(self, target_arch: str = "gqa", target_kv_heads: int | None = None) -> None:
        self.target_arch = target_arch
        self.target_kv_heads = target_kv_heads

    def cast(self, src_module: nn.Module, src_spec: AttentionSpec) -> nn.Module:
        dst_kv = self.target_kv_heads if self.target_kv_heads is not None else src_spec.num_kv_heads
        dst_spec = src_spec.with_arch(self.target_arch, num_kv_heads=dst_kv)
        dst = GQAAttention(dst_spec)

        with torch.no_grad():
            if hasattr(src_module, "q_proj"):
                _copy_linear_weights(dst.q_proj, src_module.q_proj)
            if hasattr(src_module, "o_proj"):
                _copy_linear_weights(dst.o_proj, src_module.o_proj)

            for attr in ("k_proj", "v_proj"):
                if hasattr(src_module, attr):
                    src_lin: nn.Linear = getattr(src_module, attr)
                    dst_lin: nn.Linear = getattr(dst, attr)
                    if src_spec.num_kv_heads != dst_kv and src_spec.num_kv_heads % dst_kv == 0:
                        dst_lin.weight.copy_(
                            _compress_kv_heads(src_lin.weight, src_spec.num_kv_heads, dst_kv, src_spec.head_dim)
                        )
                        if dst_lin.bias is not None and src_lin.bias is not None:
                            b = src_lin.bias.view(dst_kv, src_spec.num_kv_heads // dst_kv, src_spec.head_dim)
                            dst_lin.bias.copy_(b.mean(dim=1).reshape(dst_kv * src_spec.head_dim))
                    else:
                        _copy_linear_weights(dst_lin, src_lin)
        return dst


class AttentionToLinearCaster(ModuleCaster):
    """Heterogeneous caster: MHA/GQA -> LinearAttention with Q/K/V/O transfer."""

    def cast(self, src_module: nn.Module, src_spec: AttentionSpec) -> nn.Module:
        dst = LinearAttention(src_spec)
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if hasattr(src_module, attr):
                _copy_linear_weights(getattr(dst, attr), getattr(src_module, attr))
        return dst


class AttentionToGatedSSMCaster(ModuleCaster):
    """Heterogeneous caster: MHA/GQA -> GatedSSMBlock using V/Q/O projections."""

    def cast(self, src_module: nn.Module, src_spec: AttentionSpec) -> nn.Module:
        dst = GatedSSMBlock(src_spec)
        if hasattr(src_module, "v_proj"):
            src_v: nn.Linear = src_module.v_proj
            # If GQA has fewer KV rows than hidden_size, repeat along head groups.
            with torch.no_grad():
                if src_v.weight.shape == dst.in_proj.weight.shape:
                    dst.in_proj.weight.copy_(src_v.weight)
                else:
                    repeat = max(1, dst.in_proj.weight.shape[0] // src_v.weight.shape[0])
                    tiled = src_v.weight.repeat(repeat, 1)
                    out_min = min(dst.in_proj.weight.shape[0], tiled.shape[0])
                    in_min = min(dst.in_proj.weight.shape[1], tiled.shape[1])
                    dst.in_proj.weight.zero_()
                    dst.in_proj.weight[:out_min, :in_min].copy_(tiled[:out_min, :in_min])
        if hasattr(src_module, "q_proj"):
            _copy_linear_weights(dst.gate_proj, src_module.q_proj)
        if hasattr(src_module, "o_proj"):
            _copy_linear_weights(dst.o_proj, src_module.o_proj)
        return dst


class CasterRegistry:
    """Registry mapping ``(src_arch, dst_arch)`` pairs to ``ModuleCaster`` factories."""

    def __init__(self) -> None:
        self._registry: Dict[Tuple[str, str], Callable[[], ModuleCaster]] = {}

    def register(self, src_arch: str, dst_arch: str) -> Callable[[Type[ModuleCaster]], Type[ModuleCaster]]:
        def decorator(cls: Type[ModuleCaster]) -> Type[ModuleCaster]:
            self._registry[(src_arch.lower(), dst_arch.lower())] = cls
            return cls

        return decorator

    def register_factory(self, src_arch: str, dst_arch: str, factory: Callable[[], ModuleCaster]) -> None:
        self._registry[(src_arch.lower(), dst_arch.lower())] = factory

    def cast_module(self, src_module: nn.Module, dst_arch: str) -> nn.Module:
        src_spec = AttentionSpec.from_module(src_module)
        key = (src_spec.arch_type.lower(), dst_arch.lower())
        factory = self._registry.get(key) or self._registry.get(("*", dst_arch.lower()))
        if factory is None:
            raise KeyError(
                f"No caster registered for {src_spec.arch_type!r} -> {dst_arch!r}. "
                f"Available pairs: {sorted(self._registry.keys())}"
            )
        caster = factory()
        return caster.cast(src_module, src_spec)


default_registry = CasterRegistry()
default_registry.register_factory("mha", "mha", lambda: SameTypeAttentionCaster("mha"))
default_registry.register_factory("gqa", "gqa", lambda: SameTypeAttentionCaster("gqa"))
default_registry.register_factory("mha", "gqa", lambda: SameTypeAttentionCaster("gqa"))
default_registry.register_factory("*", "linear_attention", AttentionToLinearCaster)
default_registry.register_factory("*", "gated_ssm", AttentionToGatedSSMCaster)


def cast_attention_module(src_module: nn.Module, dst_arch: str) -> nn.Module:
    """Convenience helper using the default ``CasterRegistry``."""
    return default_registry.cast_module(src_module, dst_arch)
