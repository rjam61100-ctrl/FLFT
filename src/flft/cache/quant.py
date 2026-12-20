"""Pluggable quantization codecs for activation cache storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from flft.config import QuantFormat


@dataclass
class QuantizedTensor:
    """Container holding a quantized tensor and its dequantization metadata."""

    data: torch.Tensor
    quant_format: QuantFormat
    orig_dtype: torch.dtype
    scale: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        total = self.data.numel() * self.data.element_size()
        if self.scale is not None:
            total += self.scale.numel() * self.scale.element_size()
        return total

    def to_dict(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = {f"{prefix}.data": self.data.contiguous()}
        if self.scale is not None:
            out[f"{prefix}.scale"] = self.scale.contiguous()
        return out


_DTYPE_NAMES: Dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}
_NAME_TO_DTYPE: Dict[str, torch.dtype] = {v: k for k, v in _DTYPE_NAMES.items()}


def _has_fp8() -> bool:
    return hasattr(torch, "float8_e4m3fn")


def quantize_tensor(
    tensor: torch.Tensor,
    quant_format: QuantFormat = "int8_per_token",
) -> QuantizedTensor:
    """Quantize an activation tensor for low-precision cache storage.

    ``int8_per_token`` computes symmetric absmax scaling along the last
    dimension, preserving accuracy in the presence of Transformer outliers.
    """
    orig_dtype = tensor.dtype
    t = tensor.detach()

    if quant_format == "fp32":
        return QuantizedTensor(data=t.to(torch.float32), quant_format="fp32", orig_dtype=orig_dtype)

    if quant_format == "fp16":
        return QuantizedTensor(data=t.to(torch.float16), quant_format="fp16", orig_dtype=orig_dtype)

    if quant_format == "bf16":
        return QuantizedTensor(data=t.to(torch.bfloat16), quant_format="bf16", orig_dtype=orig_dtype)

    if quant_format == "int8_per_token":
        t_f32 = t.to(torch.float32)
        absmax = t_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (absmax / 127.0).to(torch.float16)
        q = torch.round(t_f32 / scale.to(torch.float32)).clamp(-127, 127).to(torch.int8)
        return QuantizedTensor(
            data=q,
            quant_format="int8_per_token",
            orig_dtype=orig_dtype,
            scale=scale,
        )

    if quant_format == "fp8_e4m3fn":
        if _has_fp8():
            fp8_dtype = torch.float8_e4m3fn
            t_f32 = t.to(torch.float32)
            # Dynamic per-tensor scaling to stay safely inside FP8 E4M3 range (448.0).
            absmax = t_f32.abs().amax().clamp(min=1e-8)
            scale = (absmax / 448.0).to(torch.float32).reshape(1)
            q = (t_f32 / scale).clamp(-448.0, 448.0).to(fp8_dtype)
            return QuantizedTensor(
                data=q,
                quant_format="fp8_e4m3fn",
                orig_dtype=orig_dtype,
                scale=scale,
            )
        # Graceful fallback when runtime PyTorch build lacks float8_e4m3fn.
        return quantize_tensor(t, quant_format="int8_per_token")

    raise ValueError(f"Unsupported quant_format: {quant_format}")


def dequantize_tensor(
    qtensor: QuantizedTensor,
    target_dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Restore a quantized activation tensor to floating point."""
    out_dtype = target_dtype if target_dtype is not None else qtensor.orig_dtype
    data = qtensor.data
    if device is not None:
        data = data.to(device, non_blocking=True)

    if qtensor.quant_format in ("fp32", "fp16", "bf16"):
        return data.to(out_dtype)

    if qtensor.quant_format in ("int8_per_token", "fp8_e4m3fn"):
        if qtensor.scale is None:
            raise ValueError(f"Missing scale tensor for format {qtensor.quant_format}")
        scale = qtensor.scale
        if device is not None:
            scale = scale.to(device, non_blocking=True)
        return (data.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)

    raise ValueError(f"Unsupported quant_format: {qtensor.quant_format}")


def dtype_to_name(dtype: torch.dtype) -> str:
    return _DTYPE_NAMES.get(dtype, "float32")


def name_to_dtype(name: str) -> torch.dtype:
    return _NAME_TO_DTYPE.get(name, torch.float32)


def compression_stats(original: torch.Tensor, quantized: QuantizedTensor) -> Tuple[int, int, float]:
    """Return (orig_bytes, quant_bytes, compression_ratio)."""
    orig_bytes = original.numel() * original.element_size()
    quant_bytes = quantized.nbytes
    ratio = orig_bytes / max(quant_bytes, 1)
    return orig_bytes, quant_bytes, ratio
