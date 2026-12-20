"""Deterministic rule-based Dynamic Local Freeze Router."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import torch

from flft.config import PolicyConfig


class FreezeAction(str, Enum):
    """Action decided by the policy router for a given step/layer."""

    FREEZE = "freeze"
    UNFREEZE_LOCAL = "unfreeze_local"
    UNFREEZE_DISTILL = "unfreeze_distill"


@dataclass
class PolicyContext:
    """Observable training metrics fed into the rule-based router."""

    epoch: int
    step: int
    loss: Optional[float] = None
    grad_norm: Optional[float] = None
    vram_ratio: Optional[float] = None
    layer_idx: Optional[int] = None


@dataclass
class FreezeDecision:
    """Router output including reason string for reproducibility & logging."""

    action: FreezeAction
    reason: str
    target_layers: List[int]

    @property
    def should_unfreeze(self) -> bool:
        return self.action != FreezeAction.FREEZE


def query_vram_ratio(device: torch.device | str = "cuda") -> float:
    """Return current CUDA memory utilization ratio in [0.0, 1.0], or 0.0 on CPU."""
    if not torch.cuda.is_available():
        return 0.0
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    if total_bytes <= 0:
        return 0.0
    return float(total_bytes - free_bytes) / float(total_bytes)


class DynamicLocalFreezeRouter:
    """Zero-parameter deterministic router controlling freeze/unfreeze events.

    Policy precedence:
    1. Epoch 0 (capture phase) always keeps the base model frozen.
    2. VRAM safety guard immediately forces FREEZE when utilization exceeds ceiling.
    3. Hysteresis keeps an active unfreeze open for ``min_unfreeze_steps``.
    4. Cooldown blocks immediate re-triggering for ``cooldown_steps`` after freezing.
    5. Triggers: step period, loss stall counter, or gradient norm threshold.
    """

    def __init__(self, config: PolicyConfig, default_layers: Optional[List[int]] = None) -> None:
        self.config = config
        self.default_layers = list(default_layers) if default_layers is not None else []
        self._best_loss: Optional[float] = None
        self._stall_count: int = 0
        self._remaining_unfreeze: int = 0
        self._remaining_cooldown: int = 0
        self._history: List[Dict[str, object]] = []

    @property
    def stall_count(self) -> int:
        return self._stall_count

    @property
    def history(self) -> List[Dict[str, object]]:
        return list(self._history)

    def reset_state(self) -> None:
        self._best_loss = None
        self._stall_count = 0
        self._remaining_unfreeze = 0
        self._remaining_cooldown = 0
        self._history.clear()

    def _update_loss_tracker(self, loss: Optional[float]) -> None:
        if loss is None:
            return
        if self._best_loss is None or loss < (self._best_loss - self.config.stall_min_delta):
            self._best_loss = loss
            self._stall_count = 0
        else:
            self._stall_count += 1

    def _select_layers(self, ctx: PolicyContext) -> List[int]:
        if ctx.layer_idx is not None:
            return [ctx.layer_idx]
        if self.config.unfreeze_layers is not None:
            return list(self.config.unfreeze_layers)
        return list(self.default_layers)

    def _unfreeze_action(self) -> FreezeAction:
        return (
            FreezeAction.UNFREEZE_DISTILL
            if self.config.enable_local_distill
            else FreezeAction.UNFREEZE_LOCAL
        )

    def decide(self, ctx: PolicyContext) -> FreezeDecision:
        """Compute deterministic freeze/unfreeze decision for the current step."""
        self._update_loss_tracker(ctx.loss)
        vram_ratio = ctx.vram_ratio if ctx.vram_ratio is not None else query_vram_ratio()
        target_layers = self._select_layers(ctx)

        # 1. Epoch 0 is capture-only.
        if ctx.epoch == 0:
            decision = FreezeDecision(FreezeAction.FREEZE, "capture_epoch", [])
            return self._record(ctx, decision, vram_ratio)

        # 2. Hard VRAM safety guard always wins.
        if vram_ratio >= self.config.max_vram_ratio:
            self._remaining_unfreeze = 0
            self._remaining_cooldown = self.config.cooldown_steps
            decision = FreezeDecision(
                FreezeAction.FREEZE,
                f"vram_guard({vram_ratio:.2f}>={self.config.max_vram_ratio:.2f})",
                [],
            )
            return self._record(ctx, decision, vram_ratio)

        # 3. Hysteresis: finish active unfreeze window.
        if self._remaining_unfreeze > 0:
            self._remaining_unfreeze -= 1
            if self._remaining_unfreeze == 0:
                self._remaining_cooldown = self.config.cooldown_steps
            decision = FreezeDecision(self._unfreeze_action(), "hysteresis_hold", target_layers)
            return self._record(ctx, decision, vram_ratio)

        # 4. Cooldown: suppress thrashing immediately after unfreezing.
        if self._remaining_cooldown > 0:
            self._remaining_cooldown -= 1
            decision = FreezeDecision(
                FreezeAction.FREEZE,
                f"cooldown({self._remaining_cooldown + 1})",
                [],
            )
            return self._record(ctx, decision, vram_ratio)

        # 5. Deterministic trigger rules.
        reason: Optional[str] = None
        if self.config.unfreeze_every_n > 0 and ctx.step > 0 and (ctx.step % self.config.unfreeze_every_n == 0):
            reason = f"period_step({ctx.step})"
        elif self.config.stall_patience > 0 and self._stall_count >= self.config.stall_patience:
            reason = f"loss_stall({self._stall_count})"
            self._stall_count = 0
        elif ctx.grad_norm is not None and ctx.grad_norm > self.config.grad_norm_threshold:
            reason = f"grad_norm({ctx.grad_norm:.3f}>{self.config.grad_norm_threshold:.3f})"

        if reason is not None and target_layers:
            hold = max(self.config.min_unfreeze_steps - 1, 0)
            self._remaining_unfreeze = hold
            if hold == 0:
                self._remaining_cooldown = self.config.cooldown_steps
            decision = FreezeDecision(self._unfreeze_action(), reason, target_layers)
            return self._record(ctx, decision, vram_ratio)

        decision = FreezeDecision(FreezeAction.FREEZE, "default_reuse", [])
        return self._record(ctx, decision, vram_ratio)

    def _record(
        self,
        ctx: PolicyContext,
        decision: FreezeDecision,
        vram_ratio: float,
    ) -> FreezeDecision:
        self._history.append(
            {
                "epoch": ctx.epoch,
                "step": ctx.step,
                "action": decision.action.value,
                "reason": decision.reason,
                "target_layers": list(decision.target_layers),
                "vram_ratio": round(vram_ratio, 4),
            }
        )
        return decision
