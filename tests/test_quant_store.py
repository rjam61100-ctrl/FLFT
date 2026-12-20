"""Tests for quantization codecs, ActivationCacheStore, and ActivationRingBuffer."""

from pathlib import Path

import pytest
import torch

from flft.cache import (
    ActivationCacheStore,
    ActivationRingBuffer,
    compression_stats,
    dequantize_tensor,
    quantize_tensor,
)
from flft.config import CacheConfig, RingBufferConfig


@pytest.mark.parametrize("qfmt", ["fp32", "fp16", "bf16", "int8_per_token", "fp8_e4m3fn"])
def test_quantize_roundtrip(qfmt: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 16, 64, dtype=torch.float32)
    q = quantize_tensor(x, quant_format=qfmt)  # type: ignore[arg-type]
    y = dequantize_tensor(q, target_dtype=torch.float32)

    assert y.shape == x.shape
    cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)
    assert cos.item() > 0.99

    if qfmt in ("int8_per_token", "fp16", "bf16"):
        _, _, ratio = compression_stats(x, q)
        assert ratio >= 1.8


@pytest.mark.parametrize("backend", ["safetensors", "torch"])
def test_cache_store_write_and_read(tmp_path: Path, backend: str) -> None:
    cfg = CacheConfig(
        cache_dir=str(tmp_path / f"cache_{backend}"),
        quant_format="int8_per_token",
        backend=backend,  # type: ignore[arg-type]
    )
    store = ActivationCacheStore(cfg)

    h1 = torch.randn(2, 8, 32)
    h2 = torch.randn(2, 8, 32)
    labels = torch.randint(0, 10, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)

    store.write_shard({1: h1, 2: h2}, labels=labels, attention_mask=mask)
    assert store.num_shards == 1
    assert store.total_samples == 2

    # Reload manifest from disk to verify persistence.
    reloaded = ActivationCacheStore(cfg)
    assert reloaded.num_shards == 1

    batch = reloaded.read_shard(0, layers=[2])
    assert list(batch.hidden_states.keys()) == [2]
    assert batch.labels is not None and torch.equal(batch.labels, labels)
    assert batch.attention_mask is not None and torch.equal(batch.attention_mask, mask)


def test_ring_buffer_lru_and_byte_cap() -> None:
    # Each float32 tensor of shape (16,) is 64 bytes.
    buf = ActivationRingBuffer(RingBufferConfig(max_layers=2, max_bytes=128))
    assert buf.put(0, torch.zeros(16))
    assert buf.put(1, torch.ones(16))
    assert buf.num_layers == 2
    assert buf.current_bytes == 128

    # Touch layer 0 so layer 1 becomes least recently used.
    assert buf.get(0) is not None
    assert buf.put(2, torch.full((16,), 2.0))
    assert buf.evictions == 1
    assert buf.get(1) is None
    assert buf.get(0) is not None
    assert buf.get(2) is not None

    # Oversized tensor is rejected without crashing.
    assert not buf.put(3, torch.zeros(100))
