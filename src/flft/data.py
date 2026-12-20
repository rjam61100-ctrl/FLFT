"""Flexible dataset loading utilities for FLFT CLI.

Supports:
  - Local JSONL / JSON files (``messages``, ``instruction/output``, or ``text`` schemas)
  - Hugging Face Hub dataset IDs (uses cached jsonl shards first when available)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


def _extract_pair(obj: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Normalize common SFT JSON records into (prompt, response) text pairs."""
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = obj["messages"]
        user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if user and asst:
            return (f"### 質問:\n{str(user).strip()}\n\n### 回答:\n", str(asst).strip())

    if "instruction" in obj and ("output" in obj or "response" in obj):
        inst = str(obj["instruction"]).strip()
        inp = str(obj.get("input", "")).strip()
        out = str(obj.get("output") or obj.get("response") or "").strip()
        if inst and out:
            prompt = f"### 指示:\n{inst}\n\n" + (f"### 入力:\n{inp}\n\n" if inp else "") + "### 回答:\n"
            return (prompt, out)

    if "text" in obj and isinstance(obj["text"], str) and obj["text"].strip():
        return ("", obj["text"].strip())

    return None


def _read_jsonl_or_json(path: Path, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pair = _extract_pair(json.loads(line))
                if pair is not None:
                    pairs.append(pair)
                if limit is not None and len(pairs) >= limit:
                    break
    elif path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for obj in raw:
                if isinstance(obj, dict):
                    pair = _extract_pair(obj)
                    if pair is not None:
                        pairs.append(pair)
                if limit is not None and len(pairs) >= limit:
                    break
    else:
        raise ValueError(f"Unsupported local dataset extension: {path.suffix} (expected .jsonl or .json)")
    return pairs


def _find_cached_hf_jsonl(dataset_id: str) -> List[Path]:
    safe = "datasets--" + dataset_id.replace("/", "--")
    root = Path.home() / ".cache" / "huggingface" / "hub" / safe / "snapshots"
    found = sorted(glob.glob(str(root / "*" / "**" / "*.jsonl"), recursive=True))
    return [Path(p) for p in found]


def load_raw_pairs(dataset_spec: str, max_samples: Optional[int] = None) -> List[Tuple[str, str]]:
    """Load (prompt, response) pairs from a local file/dir or HF dataset ID."""
    cleaned = dataset_spec.strip().strip('"').strip("'")
    p = Path(cleaned).expanduser()
    if p.exists():
        if p.is_file():
            return _read_jsonl_or_json(p, limit=max_samples)
        if p.is_dir():
            pairs: List[Tuple[str, str]] = []
            for child in sorted(list(p.glob("*.jsonl")) + list(p.glob("*.json"))):
                rem = None if max_samples is None else max(max_samples - len(pairs), 0)
                if rem == 0:
                    break
                pairs.extend(_read_jsonl_or_json(child, limit=rem))
            return pairs

    # Check local Hugging Face cache first (instant & offline-friendly).
    cached = _find_cached_hf_jsonl(cleaned)
    if cached:
        pairs = []
        for fpath in cached:
            rem = None if max_samples is None else max(max_samples - len(pairs), 0)
            if rem == 0:
                break
            pairs.extend(_read_jsonl_or_json(fpath, limit=rem))
        if pairs:
            return pairs

    # Fall back to online Hugging Face `datasets` if installed.
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise FileNotFoundError(
            f"Dataset '{cleaned}' not found locally or in HF cache, "
            "and the optional 'datasets' package is not installed (`pip install datasets`)."
        ) from exc

    ds = load_dataset(cleaned, split="train")
    pairs = []
    for row in ds:
        pair = _extract_pair(dict(row))
        if pair is not None:
            pairs.append(pair)
        if max_samples is not None and len(pairs) >= max_samples:
            break
    return pairs


def tokenize_pairs(
    pairs: List[Tuple[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> List[Dict[str, torch.Tensor]]:
    """Tokenize (prompt, response) pairs with prompt-masked causal LM labels."""
    items: List[Dict[str, torch.Tensor]] = []
    for prompt, response in pairs:
        full = prompt + response
        p_len = 0
        if prompt:
            p_ids = tokenizer(
                prompt,
                add_special_tokens=True,
                truncation=True,
                max_length=max(max_seq_len // 2, 1),
            )["input_ids"]
            p_len = len(p_ids)

        enc = tokenizer(
            full,
            add_special_tokens=True,
            truncation=True,
            max_length=max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        labels = input_ids.clone()
        if p_len > 0:
            labels[:p_len] = -100
        labels[attention_mask == 0] = -100
        if (labels != -100).sum().item() == 0:
            labels[-1] = input_ids[-1]
        items.append({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    return items


def split_and_tokenize(
    dataset_spec: str,
    tokenizer: Any,
    num_train: int,
    num_eval: int,
    max_seq_len: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Load, deterministically shuffle, split, and tokenize dataset."""
    needed = num_train + num_eval
    pairs = load_raw_pairs(dataset_spec, max_samples=needed)
    if not pairs:
        raise ValueError(f"No valid training records found in dataset '{dataset_spec}'.")

    if len(pairs) < num_train:
        num_train = len(pairs)
        num_eval = 0
    elif len(pairs) < needed:
        num_eval = max(len(pairs) - num_train, 0)

    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g).tolist()
    pairs = [pairs[i] for i in perm]

    train_items = tokenize_pairs(pairs[:num_train], tokenizer, max_seq_len)
    eval_items = tokenize_pairs(pairs[num_train : num_train + num_eval], tokenizer, max_seq_len) if num_eval > 0 else []
    return train_items, eval_items
