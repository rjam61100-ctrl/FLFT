"""Bounded LRU ring buffer for in-block recomputation during dynamic unfreeze."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional

import torch

from flft.config import RingBufferConfig


class ActivationRingBuffer:
    """Stores recent pre-computed layer inputs to avoid upstream recomputation.

    Enforces both ``max_layers`` and ``max_bytes`` limits using LRU eviction so
    embedded buffers cannot grow unboundedly in RAM or VRAM.
    """

    def __init__(self, config: RingBufferConfig) -> None:
        self.config = config
        self._entries: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._current_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def current_bytes(self) -> int:
        return self._current_bytes

    @property
    def num_layers(self) -> int:
        return len(self._entries)

    @staticmethod
    def _tensor_nbytes(tensor: torch.Tensor) -> int:
        return tensor.numel() * tensor.element_size()

    def put(self, layer_idx: int, activation: torch.Tensor) -> bool:
        """Insert or update a layer activation, evicting oldest entries if needed.

        Returns False if the single tensor exceeds ``max_bytes`` and was skipped.
        """
        detached = activation.detach()
        size = self._tensor_nbytes(detached)

        if size > self.config.max_bytes or self.config.max_layers <= 0:
            return False

        if layer_idx in self._entries:
            old = self._entries.pop(layer_idx)
            self._current_bytes -= self._tensor_nbytes(old)

        while self._entries and (
            len(self._entries) >= self.config.max_layers
            or self._current_bytes + size > self.config.max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._current_bytes -= self._tensor_nbytes(evicted)
            self.evictions += 1

        self._entries[layer_idx] = detached
        self._entries.move_to_end(layer_idx)
        self._current_bytes += size
        return True

    def get(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Fetch cached activation for ``layer_idx`` and mark it most-recently used."""
        tensor = self._entries.get(layer_idx)
        if tensor is None:
            self.misses += 1
            return None
        self._entries.move_to_end(layer_idx)
        self.hits += 1
        return tensor

    def clear(self) -> None:
        self._entries.clear()
        self._current_bytes = 0

    def stats(self) -> Dict[str, int]:
        return {
            "num_layers": self.num_layers,
            "current_bytes": self._current_bytes,
            "max_bytes": self.config.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
