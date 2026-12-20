"""End-to-end test for FLFTTrainer (capture + reuse + dynamic local unfreeze)."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from flft.config import CacheConfig, FLFTConfig, PolicyConfig, RingBufferConfig
from flft.engine import FLFTTrainer
from flft.swap import AttentionSpec, GQAAttention


class TinyBlock(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        spec = AttentionSpec(
            arch_type="gqa",
            hidden_size=hidden_size,
            num_heads=4,
            num_kv_heads=2,
            head_dim=hidden_size // 4,
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = GQAAttention(spec)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([TinyBlock(hidden_size) for _ in range(num_layers)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x


def test_flft_trainer_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(123)
    vocab_size = 64
    hidden_size = 32
    backbone = TinyBackbone(vocab_size=vocab_size, hidden_size=hidden_size, num_layers=4)
    head = nn.Linear(hidden_size, vocab_size)

    batches = [
        {
            "input_ids": torch.randint(0, vocab_size, (4, 8)),
            "labels": torch.randint(0, vocab_size, (4, 8)),
        }
        for _ in range(6)
    ]

    cfg = FLFTConfig(
        cache=CacheConfig(
            cache_dir=str(tmp_path / "cache"),
            quant_format="int8_per_token",
            capture_layers=[2, 3],
        ),
        ring_buffer=RingBufferConfig(max_layers=2, max_bytes=8 * 1024 * 1024),
        policy=PolicyConfig(
            unfreeze_every_n=5,
            min_unfreeze_steps=1,
            cooldown_steps=1,
            unfreeze_layers=[3],
        ),
        learning_rate=5e-2,
        num_epochs=4,
        device="cpu",
    )

    def loss_fn(logits: torch.Tensor, cached) -> torch.Tensor:
        assert cached.labels is not None
        return F.cross_entropy(logits.reshape(-1, vocab_size), cached.labels.reshape(-1))

    trainer = FLFTTrainer(backbone, head, loss_fn, cfg)
    report = trainer.fit(batches)

    assert len(report.epochs) == 4
    assert report.epochs[0].phase == "capture"
    assert all(e.phase == "reuse" for e in report.epochs[1:])
    assert report.total_unfreeze_events >= 1
    # Loss should clearly decrease across reuse epochs.
    assert report.epochs[-1].avg_loss < report.epochs[1].avg_loss
    # Backbone parameters must remain frozen after training.
    assert all(not p.requires_grad for p in backbone.parameters())
