"""Epoch 1 capture engine for Epoch-Split Reuse."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

from flft.cache.store import ActivationCacheStore


@dataclass
class CaptureStats:
    num_shards: int
    num_samples: int
    elapsed_sec: float
    captured_layers: List[int]


def resolve_layer_list(model: nn.Module, explicit_attr: Optional[str] = None) -> nn.ModuleList:
    """Locate the primary Transformer block list on a model."""
    candidates = [explicit_attr] if explicit_attr else [
        "layers",
        "blocks",
        "h",
        "model.layers",
        "transformer.h",
        "transformer.layers",
    ]
    for path in candidates:
        if not path:
            continue
        cur: Any = model
        found = True
        for part in path.split("."):
            if not hasattr(cur, part):
                found = False
                break
            cur = getattr(cur, part)
        if found and isinstance(cur, nn.ModuleList):
            return cur
    raise AttributeError(
        f"Could not locate block ModuleList on {type(model).__name__}. "
        "Pass layer_list_attr explicitly."
    )


def normalize_layer_indices(layer_indices: Sequence[int], num_layers: int) -> List[int]:
    """Convert negative indices (e.g. -1) into sorted unique non-negative indices."""
    resolved = set()
    for idx in layer_indices:
        norm = idx if idx >= 0 else num_layers + idx
        if not (0 <= norm < num_layers):
            raise IndexError(f"Layer index {idx} out of range for model with {num_layers} layers")
        resolved.add(norm)
    return sorted(resolved)


def _extract_primary_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported layer output type: {type(output).__name__}")


def capture_activations(
    model: nn.Module,
    dataloader: Iterable[Dict[str, torch.Tensor]],
    store: ActivationCacheStore,
    capture_layers: Sequence[int],
    device: torch.device | str = "cpu",
    layer_list_attr: Optional[str] = None,
    forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], Any]] = None,
    clear_existing: bool = True,
) -> CaptureStats:
    """Run Epoch 1 forward-only pass and persist layer boundary hidden states."""
    if clear_existing:
        store.clear()

    layers = resolve_layer_list(model, explicit_attr=layer_list_attr)
    norm_layers = normalize_layer_indices(capture_layers, len(layers))

    model.eval()
    prev_grad_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad = False

    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            captured[layer_idx] = _extract_primary_tensor(out).detach()

        return _hook

    for idx in norm_layers:
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))

    t0 = time.perf_counter()
    num_samples = 0
    try:
        with torch.inference_mode():
            for batch in dataloader:
                captured.clear()
                moved = {
                    k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if forward_fn is not None:
                    forward_fn(model, moved)
                elif "input_ids" in moved:
                    kwargs: Dict[str, Any] = {"input_ids": moved["input_ids"]}
                    if "attention_mask" in moved:
                        kwargs["attention_mask"] = moved["attention_mask"]
                    if "position_ids" in moved:
                        kwargs["position_ids"] = moved["position_ids"]
                    model(**kwargs)
                elif "inputs_embeds" in moved:
                    model(inputs_embeds=moved["inputs_embeds"])
                elif "hidden_states" in moved:
                    model(moved["hidden_states"])
                else:
                    raise KeyError(
                        "Batch must contain 'input_ids', 'inputs_embeds', or 'hidden_states', "
                        "or pass a custom forward_fn."
                    )

                if len(captured) != len(norm_layers):
                    missing = sorted(set(norm_layers) - set(captured.keys()))
                    raise RuntimeError(f"Failed to capture layers: {missing}")

                meta = store.write_shard(
                    hidden_states=captured,
                    labels=moved.get("labels"),
                    attention_mask=moved.get("attention_mask"),
                    position_ids=moved.get("position_ids"),
                )
                num_samples += meta.num_samples
    finally:
        for h in handles:
            h.remove()
        for p, flag in zip(model.parameters(), prev_grad_flags):
            p.requires_grad = flag

    elapsed = time.perf_counter() - t0
    return CaptureStats(
        num_shards=store.num_shards,
        num_samples=num_samples,
        elapsed_sec=elapsed,
        captured_layers=norm_layers,
    )
