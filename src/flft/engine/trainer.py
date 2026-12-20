"""FLFT Trainer implementing Epoch-Split Reuse, Dynamic Unfreeze, and Local Distillation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from flft.cache.buffer import ActivationRingBuffer
from flft.cache.store import ActivationCacheStore, CachedBatch
from flft.config import FLFTConfig
from flft.engine.capture import (
    CaptureStats,
    capture_activations,
    normalize_layer_indices,
    resolve_layer_list,
)
from flft.router.policy import DynamicLocalFreezeRouter, FreezeAction, PolicyContext


@dataclass
class EpochMetrics:
    epoch: int
    avg_loss: float
    elapsed_sec: float
    num_steps: int
    unfreeze_events: int
    phase: str  # "capture" or "reuse"


@dataclass
class TrainingReport:
    capture_stats: CaptureStats
    epochs: List[EpochMetrics] = field(default_factory=list)
    buffer_stats: Dict[str, int] = field(default_factory=dict)
    router_history: List[Dict[str, object]] = field(default_factory=list)

    @property
    def total_unfreeze_events(self) -> int:
        return sum(e.unfreeze_events for e in self.epochs)

    @property
    def avg_reuse_epoch_sec(self) -> float:
        reuse = [e.elapsed_sec for e in self.epochs if e.phase == "reuse"]
        return sum(reuse) / max(len(reuse), 1)


def default_distill_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Combined MSE + cosine alignment loss for block-local distillation."""
    mse = F.mse_loss(student, teacher)
    cos = 1.0 - F.cosine_similarity(
        student.reshape(-1, student.shape[-1]),
        teacher.reshape(-1, teacher.shape[-1]),
        dim=-1,
    ).mean()
    return mse + 0.5 * cos


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported layer output type: {type(output).__name__}")


def _grad_norm(module: nn.Module) -> float:
    total_sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            total_sq += float(torch.sum(g * g).item())
    return total_sq ** 0.5


class FLFTTrainer:
    """Orchestrates Frozen-Local Fine-Tuning across capture and reuse epochs.

    Parameters
    ----------
    base_model:
        Frozen backbone Transformer whose block outputs are captured in Epoch 1
        and fetched on demand only when the router decides to unfreeze.
    trainable_module:
        Lightweight module trained directly from cached activations during
        Epoch 2+ (e.g., side adapter, LoRA-free tail head, or swapped head).
    loss_fn:
        Computes scalar task loss from ``(trainable_output, cached_batch)``.
    config:
        Top-level ``FLFTConfig``.
    layer_list_attr:
        Optional dotted attribute path to the block ``ModuleList`` on ``base_model``.
    local_loss_fn:
        Optional override for local distillation loss ``(student, teacher) -> scalar``.
    """

    def __init__(
        self,
        base_model: nn.Module,
        trainable_module: nn.Module,
        loss_fn: Callable[[torch.Tensor, CachedBatch], torch.Tensor],
        config: FLFTConfig,
        layer_list_attr: Optional[str] = None,
        local_loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        capture_forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], Any]] = None,
    ) -> None:
        self.base_model = base_model
        self.trainable_module = trainable_module
        self.loss_fn = loss_fn
        self.config = config
        self.device = torch.device(config.resolve_device())
        self.layer_list_attr = layer_list_attr
        self.local_loss_fn = local_loss_fn or default_distill_loss
        self.capture_forward_fn = capture_forward_fn

        self.store = ActivationCacheStore(config.cache)
        self.ring_buffer = ActivationRingBuffer(config.ring_buffer)

        self._layers = resolve_layer_list(self.base_model, explicit_attr=layer_list_attr)
        self._capture_layers = normalize_layer_indices(config.cache.capture_layers, len(self._layers))
        self.router = DynamicLocalFreezeRouter(config.policy, default_layers=self._capture_layers)

        # Keep backbone permanently frozen outside on-demand local unfreeze steps.
        self.base_model.to(self.device)
        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad = False

        self.trainable_module.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.trainable_module.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    def _local_unfreeze_step(self, batch: CachedBatch, layer_idx: int) -> float:
        """Execute an on-demand local forward/backward update for ``layer_idx``."""
        prev_idx = layer_idx - 1
        src_act = self.ring_buffer.get(prev_idx)
        if src_act is None:
            src_act = batch.hidden_states.get(prev_idx)
            if src_act is not None:
                self.ring_buffer.put(prev_idx, src_act)

        target_act = batch.hidden_states.get(layer_idx)
        if src_act is None or target_act is None:
            return 0.0

        layer = self._layers[layer_idx]
        # On-demand parameter activation for this single block only.
        for p in layer.parameters():
            p.requires_grad = True
        layer.train()

        local_opt = torch.optim.SGD(layer.parameters(), lr=self.config.learning_rate * 0.1)
        local_opt.zero_grad(set_to_none=True)
        try:
            pred = _extract_tensor(layer(src_act.to(self.device)))
            loss = self.local_loss_fn(pred, target_act.to(self.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(), self.config.max_grad_norm)
            local_opt.step()
            return float(loss.detach().item())
        finally:
            layer.eval()
            for p in layer.parameters():
                p.requires_grad = False

    def fit(self, dataloader: Iterable[Dict[str, torch.Tensor]]) -> TrainingReport:
        """Run Epoch 1 capture followed by Epoch 2+ frozen-local training."""
        torch.manual_seed(self.config.seed)
        self.router.reset_state()
        self.ring_buffer.clear()

        # Epoch 1 (index 0): forward-only activation capture.
        capture_stats = capture_activations(
            model=self.base_model,
            dataloader=dataloader,
            store=self.store,
            capture_layers=self._capture_layers,
            device=self.device,
            layer_list_attr=self.layer_list_attr,
            forward_fn=self.capture_forward_fn,
            clear_existing=True,
        )

        report = TrainingReport(
            capture_stats=capture_stats,
            epochs=[
                EpochMetrics(
                    epoch=0,
                    avg_loss=0.0,
                    elapsed_sec=capture_stats.elapsed_sec,
                    num_steps=capture_stats.num_shards,
                    unfreeze_events=0,
                    phase="capture",
                )
            ],
        )

        final_layer = self._capture_layers[-1]
        global_step = 0

        # Epoch 2+ (index >= 1): base model forward/backward completely skipped unless routed.
        for epoch in range(1, self.config.num_epochs):
            t0 = time.perf_counter()
            self.trainable_module.train()
            epoch_loss = 0.0
            steps = 0
            unfreeze_events = 0

            for batch in self.store.iter_shards(
                layers=self._capture_layers,
                device=self.device,
                shuffle=self.config.shuffle,
                seed=self.config.seed + epoch,
            ):
                # Keep ring buffer warm with bounded LRU capacity.
                for lidx, act in batch.hidden_states.items():
                    self.ring_buffer.put(lidx, act)

                h = batch.hidden_states[final_layer]
                self.optimizer.zero_grad(set_to_none=True)
                out = self.trainable_module(h)
                loss = self.loss_fn(out, batch)
                loss.backward()
                gnorm = _grad_norm(self.trainable_module)
                torch.nn.utils.clip_grad_norm_(
                    self.trainable_module.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                loss_val = float(loss.detach().item())
                epoch_loss += loss_val
                steps += 1
                global_step += 1

                decision = self.router.decide(
                    PolicyContext(
                        epoch=epoch,
                        step=global_step,
                        loss=loss_val,
                        grad_norm=gnorm,
                    )
                )
                if decision.should_unfreeze and decision.action in (
                    FreezeAction.UNFREEZE_DISTILL,
                    FreezeAction.UNFREEZE_LOCAL,
                ):
                    for target_layer in decision.target_layers:
                        if target_layer - 1 in batch.hidden_states and target_layer in batch.hidden_states:
                            self._local_unfreeze_step(batch, target_layer)
                            unfreeze_events += 1

            elapsed = time.perf_counter() - t0
            report.epochs.append(
                EpochMetrics(
                    epoch=epoch,
                    avg_loss=epoch_loss / max(steps, 1),
                    elapsed_sec=elapsed,
                    num_steps=steps,
                    unfreeze_events=unfreeze_events,
                    phase="reuse",
                )
            )

        report.buffer_stats = self.ring_buffer.stats()
        report.router_history = self.router.history
        return report
