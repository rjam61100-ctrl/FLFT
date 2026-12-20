"""Benchmark demo comparing full-backprop fine-tuning vs FLFT Epoch-Split Reuse."""

from __future__ import annotations

import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from flft.config import CacheConfig, FLFTConfig, PolicyConfig, RingBufferConfig
from flft.engine import FLFTTrainer
from flft.swap import AttentionSpec, GQAAttention, cast_attention_module


class DemoBlock(nn.Module):
    def __init__(self, hidden_size: int = 128, num_heads: int = 4, num_kv_heads: int = 2) -> None:
        super().__init__()
        spec = AttentionSpec(
            arch_type="gqa",
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=hidden_size // num_heads,
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = GQAAttention(spec)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DemoTransformer(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 128, num_layers: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([DemoBlock(hidden_size) for _ in range(num_layers)])
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def run_baseline(model: DemoTransformer, batches: list[dict[str, torch.Tensor]], epochs: int = 4) -> list[float]:
    """Standard full-model forward/backward with only head trainable (QLoRA-style backbone traversal)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True
    # Enable gradient flow through backbone activations (like LoRA adapters on lower layers).
    model.layers[0].norm1.weight.requires_grad = True

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    times: list[float] = []
    for _ in range(epochs):
        t0 = time.perf_counter()
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["labels"].reshape(-1))
            loss.backward()
            opt.step()
        times.append(time.perf_counter() - t0)
    return times


def main() -> None:
    torch.manual_seed(42)
    vocab_size = 256
    hidden_size = 128
    num_layers = 8
    epochs = 4

    batches = [
        {
            "input_ids": torch.randint(0, vocab_size, (4, 32)),
            "labels": torch.randint(0, vocab_size, (4, 32)),
        }
        for _ in range(12)
    ]

    print("=== FLFT v0.4 Benchmark Demo (CPU) ===")
    baseline_model = DemoTransformer(vocab_size, hidden_size, num_layers)
    base_times = run_baseline(baseline_model, batches, epochs=epochs)
    base_avg = sum(base_times[1:]) / len(base_times[1:])
    print(f"Baseline (full backbone traversal) epoch avg (E2+): {base_avg * 1000:.1f} ms")

    with tempfile.TemporaryDirectory() as tmpdir:
        flft_model = DemoTransformer(vocab_size, hidden_size, num_layers)
        trainable_head = nn.Linear(hidden_size, vocab_size)
        cfg = FLFTConfig(
            cache=CacheConfig(
                cache_dir=tmpdir,
                quant_format="int8_per_token",
                capture_layers=[num_layers - 2, num_layers - 1],
            ),
            ring_buffer=RingBufferConfig(max_layers=2, max_bytes=32 * 1024 * 1024),
            policy=PolicyConfig(unfreeze_every_n=25, unfreeze_layers=[num_layers - 1]),
            learning_rate=1e-2,
            num_epochs=epochs,
            device="cpu",
        )

        def loss_fn(logits: torch.Tensor, cached) -> torch.Tensor:
            return F.cross_entropy(logits.reshape(-1, vocab_size), cached.labels.reshape(-1))

        trainer = FLFTTrainer(flft_model, trainable_head, loss_fn, cfg)
        report = trainer.fit(batches)

    flft_avg = report.avg_reuse_epoch_sec
    speedup = base_avg / max(flft_avg, 1e-9)
    print(f"FLFT Epoch 1 (capture): {report.epochs[0].elapsed_sec * 1000:.1f} ms")
    print(f"FLFT Epoch 2+ (reuse) avg: {flft_avg * 1000:.1f} ms  ({speedup:.2f}x faster)")
    print(f"Unfreeze events: {report.total_unfreeze_events}")
    print(f"Loss progression (E2..E{epochs}): {[round(e.avg_loss, 3) for e in report.epochs[1:]]}")

    # Demonstrate Config-Projected Swap (GQA -> LinearAttention)
    src_attn = flft_model.layers[0].attn
    swapped = cast_attention_module(src_attn, "linear_attention")
    x = torch.randn(2, 16, hidden_size)
    print(f"Config-Projected Swap: {src_attn.arch_type} -> {swapped.arch_type}, output={tuple(swapped(x).shape)}")


if __name__ == "__main__":
    main()
