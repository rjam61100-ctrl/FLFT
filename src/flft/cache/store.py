"""Epoch-Split Activation Cache Store (safetensors / torch with mmap support)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from flft.cache.quant import (
    QuantizedTensor,
    dequantize_tensor,
    dtype_to_name,
    name_to_dtype,
    quantize_tensor,
)
from flft.config import CacheConfig, QuantFormat

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save

    _HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover - optional dependency
    _HAS_SAFETENSORS = False


@dataclass
class ShardMeta:
    shard_id: int
    filename: str
    num_samples: int
    layer_keys: List[str]
    has_labels: bool
    has_attention_mask: bool
    has_position_ids: bool
    quant_format: QuantFormat
    orig_dtype: str


@dataclass
class CachedBatch:
    """De-quantized activation batch returned during Epoch 2+ training."""

    hidden_states: Dict[int, torch.Tensor]
    labels: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None


class ActivationCacheStore:
    """Persistent shard-based store for Epoch-Split hidden state reuse.

    Supports both ``safetensors`` (zero-copy mmap reads when available) and
    standard ``torch.save`` fallback.
    """

    MANIFEST_NAME = "manifest.json"

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.root = Path(config.cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shards: List[ShardMeta] = []
        self._load_manifest_if_exists()

    @property
    def _manifest_path(self) -> Path:
        return self.root / self.MANIFEST_NAME

    @property
    def total_samples(self) -> int:
        return sum(s.num_samples for s in self.shards)

    @property
    def num_shards(self) -> int:
        return len(self.shards)

    def _effective_backend(self) -> str:
        if self.config.backend == "safetensors" and _HAS_SAFETENSORS:
            return "safetensors"
        return "torch"

    def clear(self) -> None:
        """Delete existing shard files and manifest."""
        for shard in self.shards:
            path = self.root / shard.filename
            if path.exists():
                path.unlink()
        if self._manifest_path.exists():
            self._manifest_path.unlink()
        self.shards = []

    def write_shard(
        self,
        hidden_states: Dict[int, torch.Tensor],
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> ShardMeta:
        """Quantize and persist a single batch/shard of layer boundary activations."""
        if not hidden_states:
            raise ValueError("hidden_states must not be empty")

        first_tensor = next(iter(hidden_states.values()))
        num_samples = int(first_tensor.shape[0])
        orig_dtype_name = dtype_to_name(first_tensor.dtype)

        payload: Dict[str, torch.Tensor] = {}
        layer_keys: List[str] = []
        actual_qfmt: QuantFormat = self.config.quant_format

        for layer_idx, tensor in sorted(hidden_states.items()):
            q = quantize_tensor(tensor.detach().cpu(), self.config.quant_format)
            actual_qfmt = q.quant_format
            key = f"layer_{layer_idx}"
            layer_keys.append(str(layer_idx))
            payload.update(q.to_dict(key))

        has_labels = labels is not None and self.config.save_labels
        if has_labels and labels is not None:
            payload["meta.labels"] = labels.detach().cpu().contiguous()

        has_mask = attention_mask is not None and self.config.save_attention_mask
        if has_mask and attention_mask is not None:
            payload["meta.attention_mask"] = attention_mask.detach().cpu().contiguous()

        has_pos = position_ids is not None and self.config.save_position_ids
        if has_pos and position_ids is not None:
            payload["meta.position_ids"] = position_ids.detach().cpu().contiguous()

        shard_id = len(self.shards)
        backend = self._effective_backend()
        ext = "safetensors" if backend == "safetensors" else "pt"
        filename = f"shard_{shard_id:05d}.{ext}"
        path = self.root / filename

        if backend == "safetensors":
            safetensors_save(payload, str(path))
        else:
            torch.save(payload, path)

        meta = ShardMeta(
            shard_id=shard_id,
            filename=filename,
            num_samples=num_samples,
            layer_keys=layer_keys,
            has_labels=has_labels,
            has_attention_mask=has_mask,
            has_position_ids=has_pos,
            quant_format=actual_qfmt,
            orig_dtype=orig_dtype_name,
        )
        self.shards.append(meta)
        self._save_manifest()
        return meta

    def read_shard(
        self,
        shard_id: int,
        layers: Optional[Sequence[int]] = None,
        device: torch.device | str = "cpu",
        target_dtype: Optional[torch.dtype] = None,
    ) -> CachedBatch:
        """Load and dequantize a single shard, optionally filtering layers."""
        meta = self.shards[shard_id]
        path = self.root / meta.filename
        requested = None if layers is None else {str(i) for i in layers}
        orig_dtype = name_to_dtype(meta.orig_dtype)

        hidden_states: Dict[int, torch.Tensor] = {}
        labels = None
        attention_mask = None
        position_ids = None

        if path.suffix == ".safetensors" and _HAS_SAFETENSORS:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for lkey in meta.layer_keys:
                    if requested is not None and lkey not in requested:
                        continue
                    data_k = f"layer_{lkey}.data"
                    scale_k = f"layer_{lkey}.scale"
                    q = QuantizedTensor(
                        data=f.get_tensor(data_k),
                        quant_format=meta.quant_format,
                        orig_dtype=orig_dtype,
                        scale=f.get_tensor(scale_k) if scale_k in keys else None,
                    )
                    hidden_states[int(lkey)] = dequantize_tensor(q, target_dtype=target_dtype, device=device)

                if meta.has_labels and "meta.labels" in keys:
                    labels = f.get_tensor("meta.labels").to(device, non_blocking=True)
                if meta.has_attention_mask and "meta.attention_mask" in keys:
                    attention_mask = f.get_tensor("meta.attention_mask").to(device, non_blocking=True)
                if meta.has_position_ids and "meta.position_ids" in keys:
                    position_ids = f.get_tensor("meta.position_ids").to(device, non_blocking=True)
        else:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            for lkey in meta.layer_keys:
                if requested is not None and lkey not in requested:
                    continue
                data_k = f"layer_{lkey}.data"
                scale_k = f"layer_{lkey}.scale"
                q = QuantizedTensor(
                    data=payload[data_k],
                    quant_format=meta.quant_format,
                    orig_dtype=orig_dtype,
                    scale=payload.get(scale_k),
                )
                hidden_states[int(lkey)] = dequantize_tensor(q, target_dtype=target_dtype, device=device)

            if meta.has_labels and "meta.labels" in payload:
                labels = payload["meta.labels"].to(device, non_blocking=True)
            if meta.has_attention_mask and "meta.attention_mask" in payload:
                attention_mask = payload["meta.attention_mask"].to(device, non_blocking=True)
            if meta.has_position_ids and "meta.position_ids" in payload:
                position_ids = payload["meta.position_ids"].to(device, non_blocking=True)

        return CachedBatch(
            hidden_states=hidden_states,
            labels=labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

    def iter_shards(
        self,
        layers: Optional[Sequence[int]] = None,
        device: torch.device | str = "cpu",
        target_dtype: Optional[torch.dtype] = None,
        shuffle: bool = False,
        seed: int = 42,
    ):
        """Iterate over shards in order or deterministically shuffled order."""
        indices = list(range(len(self.shards)))
        if shuffle:
            g = torch.Generator()
            g.manual_seed(seed)
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]
        for idx in indices:
            yield self.read_shard(idx, layers=layers, device=device, target_dtype=target_dtype)

    def _save_manifest(self) -> None:
        data = {
            "quant_format": self.config.quant_format,
            "backend": self._effective_backend(),
            "shards": [s.__dict__ for s in self.shards],
        }
        self._manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_manifest_if_exists(self) -> None:
        if not self._manifest_path.exists():
            return
        raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        self.shards = [ShardMeta(**item) for item in raw.get("shards", [])]
