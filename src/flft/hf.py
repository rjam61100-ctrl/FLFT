"""Optional Hugging Face transformers / Hub helpers for FLFT."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch.nn as nn

from flft.swap.caster import cast_attention_module


def swap_model_attentions(
    model: nn.Module,
    target_arch: str = "linear_attention",
    layer_list_attr: str = "model.layers",
    attn_attr: str = "self_attn",
    layer_indices: Optional[list[int]] = None,
) -> int:
    """Replace attention submodules on a Hugging Face CausalLM using Config-Projected Swap.

    Returns the number of swapped layers.
    """
    from flft.engine.capture import normalize_layer_indices, resolve_layer_list

    layers = resolve_layer_list(model, explicit_attr=layer_list_attr)
    indices = (
        normalize_layer_indices(layer_indices, len(layers))
        if layer_indices is not None
        else list(range(len(layers)))
    )
    swapped = 0
    for idx in indices:
        block = layers[idx]
        if hasattr(block, attn_attr):
            src_attn = getattr(block, attn_attr)
            new_attn = cast_attention_module(src_attn, target_arch)
            setattr(block, attn_attr, new_attn)
            swapped += 1
    return swapped


def push_cache_metadata(cache_dir: str, repo_id: str, token: Optional[str] = None) -> str:
    """Upload FLFT cache manifest/artifacts to a Hugging Face Hub repository."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "Install huggingface_hub (`pip install flft[hf]`) to upload to Hugging Face Hub."
        ) from exc

    path = Path(cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"Cache directory not found: {path}")

    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(path),
        repo_id=repo_id,
        repo_type="model",
    )
    return f"https://huggingface.co/{repo_id}"
