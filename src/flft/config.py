"""Configuration dataclasses for Frozen-Local Fine-Tuning (FLFT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

QuantFormat = Literal["fp32", "fp16", "bf16", "int8_per_token", "fp8_e4m3fn"]
StorageBackend = Literal["safetensors", "torch"]


@dataclass
class CacheConfig:
    """Configuration for Epoch-Split activation cache store."""

    cache_dir: str = ".flft_cache"
    quant_format: QuantFormat = "int8_per_token"
    backend: StorageBackend = "safetensors"
    capture_layers: List[int] = field(default_factory=lambda: [-1])
    use_mmap: bool = True
    save_labels: bool = True
    save_attention_mask: bool = True
    save_position_ids: bool = False


@dataclass
class RingBufferConfig:
    """Capacity limits for the in-block recomputation ring buffer."""

    max_layers: int = 4
    max_bytes: int = 512 * 1024 * 1024  # 512 MiB default ceiling


@dataclass
class PolicyConfig:
    """Deterministic rule-based policy for dynamic local freeze/unfreeze."""

    max_vram_ratio: float = 0.85
    unfreeze_every_n: int = 50
    stall_patience: int = 5
    stall_min_delta: float = 1e-4
    grad_norm_threshold: float = 1.0
    min_unfreeze_steps: int = 2
    cooldown_steps: int = 5
    enable_local_distill: bool = True
    unfreeze_layers: Optional[List[int]] = None


@dataclass
class SwapConfig:
    """Configuration for Config-Projected architecture swap."""

    enabled: bool = False
    target_type: str = "linear_attention"
    layer_indices: Optional[List[int]] = None
    distill_warmup_steps: int = 0
    distill_loss_weight: float = 1.0


@dataclass
class FLFTConfig:
    """Top-level configuration aggregating all FLFT subsystems."""

    cache: CacheConfig = field(default_factory=CacheConfig)
    ring_buffer: RingBufferConfig = field(default_factory=RingBufferConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    swap: SwapConfig = field(default_factory=SwapConfig)
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 4
    batch_size: int = 4
    shuffle: bool = True
    seed: int = 42
    device: str = "auto"

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
