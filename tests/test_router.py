"""Tests for rule-based DynamicLocalFreezeRouter."""

from flft.config import PolicyConfig
from flft.router import DynamicLocalFreezeRouter, FreezeAction, PolicyContext


def test_router_capture_epoch_always_frozen() -> None:
    router = DynamicLocalFreezeRouter(PolicyConfig(unfreeze_every_n=1), default_layers=[2])
    dec = router.decide(PolicyContext(epoch=0, step=1, loss=10.0, grad_norm=50.0, vram_ratio=0.1))
    assert dec.action == FreezeAction.FREEZE
    assert dec.reason == "capture_epoch"


def test_router_vram_guard_overrides_trigger() -> None:
    router = DynamicLocalFreezeRouter(
        PolicyConfig(max_vram_ratio=0.80, unfreeze_every_n=1),
        default_layers=[1],
    )
    dec = router.decide(PolicyContext(epoch=1, step=1, loss=1.0, vram_ratio=0.90))
    assert dec.action == FreezeAction.FREEZE
    assert "vram_guard" in dec.reason


def test_router_period_hysteresis_and_cooldown() -> None:
    cfg = PolicyConfig(
        unfreeze_every_n=5,
        min_unfreeze_steps=2,
        cooldown_steps=2,
        stall_patience=0,
        enable_local_distill=True,
    )
    router = DynamicLocalFreezeRouter(cfg, default_layers=[3])

    assert router.decide(PolicyContext(epoch=1, step=1, vram_ratio=0.2)).action == FreezeAction.FREEZE
    dec_trigger = router.decide(PolicyContext(epoch=1, step=5, vram_ratio=0.2))
    assert dec_trigger.action == FreezeAction.UNFREEZE_DISTILL
    assert "period_step" in dec_trigger.reason

    # Hysteresis holds unfreeze for one additional step.
    dec_hold = router.decide(PolicyContext(epoch=1, step=6, vram_ratio=0.2))
    assert dec_hold.should_unfreeze
    assert dec_hold.reason == "hysteresis_hold"

    # Cooldown forces FREEZE even if grad_norm spikes.
    dec_cd = router.decide(PolicyContext(epoch=1, step=7, grad_norm=99.0, vram_ratio=0.2))
    assert dec_cd.action == FreezeAction.FREEZE
    assert "cooldown" in dec_cd.reason


def test_router_stall_trigger() -> None:
    cfg = PolicyConfig(
        unfreeze_every_n=0,
        stall_patience=3,
        stall_min_delta=1e-3,
        min_unfreeze_steps=1,
        cooldown_steps=0,
        enable_local_distill=False,
    )
    router = DynamicLocalFreezeRouter(cfg, default_layers=[2])

    assert not router.decide(PolicyContext(epoch=1, step=1, loss=1.0, vram_ratio=0.1)).should_unfreeze
    assert not router.decide(PolicyContext(epoch=1, step=2, loss=1.0, vram_ratio=0.1)).should_unfreeze
    assert not router.decide(PolicyContext(epoch=1, step=3, loss=1.0, vram_ratio=0.1)).should_unfreeze
    dec = router.decide(PolicyContext(epoch=1, step=4, loss=1.0, vram_ratio=0.1))
    assert dec.action == FreezeAction.UNFREEZE_LOCAL
    assert "loss_stall" in dec.reason
