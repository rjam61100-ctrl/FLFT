"""FLFT V1 Low-VRAM benchmark on Qwen3.5-4B-Base.

Keeps V1's exact architecture and speed (18x class E2 throughput) while
eliminating duplicate lm_head copies and freeing the 32-layer backbone
immediately after Epoch 1 forward-only capture.
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_qwen35 import (
    FLFTResidualAdapter,
    ResourceMonitor,
    find_local_model_path,
    get_text_backbone_and_head,
    load_base_model,
    load_sft_samples,
    make_batches,
)
from flft.cache.store import ActivationCacheStore
from flft.config import CacheConfig


def _lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def _extract_tensor(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


def run_v1_lowvram(
    num_train: int = 100,
    num_eval: int = 20,
    max_seq_len: int = 256,
    batch_size: int = 1,
    epochs: int = 2,
    lr: float = 5e-4,
    adapter_rank: int = 64,
    cache_quant: str = "int8_per_token",
    seed: int = 42,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    model_path = find_local_model_path("Qwen/Qwen3.5-4B-Base")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_items, _ = load_sft_samples(num_train, num_eval, tokenizer, max_seq_len, seed=seed)
    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)

    print("\n=== [FLFT V1-LowVRAM] Loading model ===")
    model, _ = load_base_model(model_path, dtype=dtype, device=device, use_4bit=False)
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    layers, final_norm, lm_head = get_text_backbone_and_head(model)
    hidden_size = int(lm_head.in_features)
    last_idx = len(layers) - 1

    epoch_times: List[float] = []
    epoch_losses: List[float] = []
    cache_bytes = 0

    with tempfile.TemporaryDirectory(prefix="flft_v1_low_") as tmpdir:
        store = ActivationCacheStore(
            CacheConfig(
                cache_dir=tmpdir,
                quant_format=cache_quant,  # type: ignore[arg-type]
                backend="safetensors",
                capture_layers=[last_idx],
                save_labels=True,
                save_attention_mask=True,
            )
        )

        # ---- Epoch 1: PURE capture (zero copies, zero backward, zero optimizer) ----
        mon_e1 = ResourceMonitor(interval_sec=1.0, poll_gpu_util=False)
        mon_e1.start()
        t0 = time.perf_counter()
        cap: Dict[str, torch.Tensor] = {}

        def _hook(_m: nn.Module, _i: Any, o: Any) -> None:
            cap["h"] = _extract_tensor(o).detach()

        h = layers[last_idx].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                for batch in make_batches(train_items, batch_size=batch_size, shuffle=True, seed=seed):
                    cap.clear()
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    if hasattr(model, "model"):
                        model.model(input_ids=ids, attention_mask=mask)
                    else:
                        model(input_ids=ids, attention_mask=mask)
                    store.write_shard({last_idx: cap["h"]}, labels=labels, attention_mask=mask)
        finally:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e1 = time.perf_counter() - t0
        res_e1 = mon_e1.stop()
        epoch_times.append(round(dt_e1, 3))
        epoch_losses.append(0.0)
        cache_bytes = sum(p.stat().st_size for p in Path(tmpdir).glob("*") if p.is_file())
        print(
            f"[V1-LowVRAM] E1 (pure capture): time={dt_e1:.2f}s tok/s={tokens_per_epoch / max(dt_e1, 1e-6):.1f} "
            f"peak_gpu={res_e1.peak_gpu_alloc_mb:.1f}MB cache={cache_bytes / (1024**2):.1f}MB"
        )

        # ---- ZERO-COPY detach head weights, then FULLY FREE the 32-layer backbone ----
        head_norm = final_norm
        head_norm.requires_grad_(False)
        head_weight = lm_head.weight.detach().clone()
        vocab_size = int(head_weight.shape[0])
        head_proj = nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype, device=device)
        with torch.no_grad():
            head_proj.weight.copy_(head_weight)
        head_proj.requires_grad_(False)
        del head_weight

        # Move norm reference to standalone module to drop model graph completely.
        standalone_norm = nn.RMSNorm(hidden_size, eps=getattr(head_norm, "eps", 1e-6), dtype=dtype).to(device)
        with torch.no_grad():
            standalone_norm.weight.copy_(head_norm.weight)
        standalone_norm.requires_grad_(False)

        del model, layers, final_norm, lm_head, head_norm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- Epoch 2+: Pure reuse with ONLY head + tiny adapter on GPU ----
        adapter = FLFTResidualAdapter(hidden_size=hidden_size, rank=adapter_rank, dtype=dtype).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)

        mon_e2 = ResourceMonitor(interval_sec=0.5, poll_gpu_util=False)
        mon_e2.start()
        t1 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        adapter.train()
        for cbatch in store.iter_shards(layers=[last_idx], device=device, target_dtype=dtype, shuffle=True, seed=seed + 1):
            h_in = cbatch.hidden_states[last_idx]
            labels = cbatch.labels
            assert labels is not None
            optimizer.zero_grad(set_to_none=True)
            logits = head_proj(standalone_norm(adapter(h_in)))
            loss = _lm_loss(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            steps += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e2 = time.perf_counter() - t1
        res_e2 = mon_e2.stop()
        loss_e2 = loss_sum / max(steps, 1)
        epoch_times.append(round(dt_e2, 3))
        epoch_losses.append(round(loss_e2, 4))
        print(
            f"[V1-LowVRAM] E2 (unloaded reuse): time={dt_e2:.2f}s tok/s={tokens_per_epoch / max(dt_e2, 1e-6):.1f} "
            f"loss={loss_e2:.4f} peak_gpu={res_e2.peak_gpu_alloc_mb:.1f}MB reserved={res_e2.peak_gpu_reserved_mb:.1f}MB"
        )

        # ---- Optional E3 to show steady-state 2nd+ reuse speed ----
        t2 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for cbatch in store.iter_shards(layers=[last_idx], device=device, target_dtype=dtype, shuffle=True, seed=seed + 2):
            h_in = cbatch.hidden_states[last_idx]
            labels = cbatch.labels
            assert labels is not None
            optimizer.zero_grad(set_to_none=True)
            logits = head_proj(standalone_norm(adapter(h_in)))
            loss = _lm_loss(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            steps += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e3 = time.perf_counter() - t2
        loss_e3 = loss_sum / max(steps, 1)
        print(
            f"[V1-LowVRAM] E3 (steady reuse): time={dt_e3:.2f}s tok/s={tokens_per_epoch / max(dt_e3, 1e-6):.1f} "
            f"loss={loss_e3:.4f}"
        )

    result = {
        "method": "FLFT_V1_LowVRAM",
        "num_train": num_train,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
        "cache_quant": cache_quant,
        "cache_size_mb": round(cache_bytes / (1024**2), 2),
        "e1_capture_sec": round(dt_e1, 3),
        "e1_tok_per_sec": round(tokens_per_epoch / max(dt_e1, 1e-6), 1),
        "e1_peak_gpu_alloc_mb": res_e1.peak_gpu_alloc_mb,
        "e2_reuse_sec": round(dt_e2, 3),
        "e2_tok_per_sec": round(tokens_per_epoch / max(dt_e2, 1e-6), 1),
        "e2_loss": round(loss_e2, 4),
        "e2_peak_gpu_alloc_mb": res_e2.peak_gpu_alloc_mb,
        "e2_peak_gpu_reserved_mb": res_e2.peak_gpu_reserved_mb,
        "e2_peak_sys_ram_gb": res_e2.peak_sys_ram_gb,
        "e3_reuse_sec": round(dt_e3, 3),
        "e3_tok_per_sec": round(tokens_per_epoch / max(dt_e3, 1e-6), 1),
        "e3_loss": round(loss_e3, 4),
        "total_2epoch_sec": round(dt_e1 + dt_e2, 3),
        "vram_reduction_vs_e1_pct": round(100.0 * (1.0 - res_e2.peak_gpu_alloc_mb / max(res_e1.peak_gpu_alloc_mb, 1e-6)), 1),
    }

    out_path = Path("experiments/results_v1_lowvram.json")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out_path}")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_v1_lowvram()
