"""Frozen-Local Fine-Tuning (FLFT) library."""

from flft.cache import (
    ActivationCacheStore,
    ActivationRingBuffer,
    CachedBatch,
    compression_stats,
    dequantize_tensor,
    quantize_tensor,
)
from flft.config import (
    CacheConfig,
    FLFTConfig,
    PolicyConfig,
    RingBufferConfig,
    SwapConfig,
)
from flft.engine import (
    CaptureStats,
    EpochMetrics,
    FLFTTrainer,
    TrainingReport,
    capture_activations,
)
from flft.router import (
    DynamicLocalFreezeRouter,
    FreezeAction,
    FreezeDecision,
    PolicyContext,
)
from flft.swap import (
    AttentionSpec,
    CasterRegistry,
    GatedSSMBlock,
    GQAAttention,
    LinearAttention,
    ModuleCaster,
    cast_attention_module,
    default_registry,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "ActivationCacheStore",
    "ActivationRingBuffer",
    "AttentionSpec",
    "CacheConfig",
    "CachedBatch",
    "CaptureStats",
    "CasterRegistry",
    "DynamicLocalFreezeRouter",
    "EpochMetrics",
    "FLFTConfig",
    "FLFTTrainer",
    "FreezeAction",
    "FreezeDecision",
    "GatedSSMBlock",
    "GQAAttention",
    "LinearAttention",
    "ModuleCaster",
    "PolicyConfig",
    "PolicyContext",
    "RingBufferConfig",
    "SwapConfig",
    "TrainingReport",
    "capture_activations",
    "cast_attention_module",
    "compression_stats",
    "default_registry",
    "dequantize_tensor",
    "quantize_tensor",
]
