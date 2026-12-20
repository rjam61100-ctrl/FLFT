"""FLFT V2 Comprehensive Experiments on Qwen3.5-4B-Base (ROCm/CUDA).

Runs three targeted V2 ablations on the EXACT same 100-sample split as V1:
  - V2-A (Unload):  Epoch 2 unloads the 32-layer backbone, proving extreme VRAM reduction.
  - V2-B (Last-K):  Captures layer (32-K-1) and fine-tunes the last K blocks (LoRA r=16)
                    via Epoch-Split Reuse, measuring the speed vs expressivity tradeoff.
  - V2-C (Swap):    Extracts AttentionSpec from a real Qwen3.5 full_attention layer,
                    casts it to LinearAttention, and warms it up via pure local distillation
                    (no upstream/downstream forward or backward).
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
    compute_eval_ppl,
    find_local_model_path,
    get_text_backbone_and_head,
    load_base_model,
    load_sft_samples,
    make_batches,
    sample_generation,
)
from flft.cache.store import ActivationCacheStore
from flft.config import CacheConfig
from flft.engine.trainer import default_distill_loss
from flft.swap import AttentionSpec, LinearAttention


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


def _compute_rotary_embeddings(
    model: nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
) -> Any:
    """Compute position_embeddings tuple expected by Qwen3.5 decoder layers."""
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    rotary = getattr(lm, "rotary_emb", None)
    if rotary is None:
        return None
    return rotary(hidden_states, position_ids)


# ---------------------------------------------------------------------------
# V2-A: Extreme Low-VRAM Epoch 2 (Backbone fully unloaded during reuse)
# ---------------------------------------------------------------------------


def run_v2_unload(
    model_path: str,
    tokenizer: Any,
    train_items: List[Dict[str, torch.Tensor]],
    eval_items: List[Dict[str, torch.Tensor]],
    batch_size: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    adapter_rank: int = 64,
    cache_quant: str = "int8_per_token",
    seed: int = 42,
) -> Dict[str, Any]:
    print("\n=== [V2-A] Unload Mode (Extreme Low-VRAM Epoch 2) ===")
    model, _ = load_base_model(model_path, dtype=dtype, device=device, use_4bit=False)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False

    layers, final_norm, lm_head = get_text_backbone_and_head(model)
    hidden_size = int(lm_head.in_features)
    last_idx = len(layers) - 1
    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)

    # Clone ONLY final_norm + lm_head so the entire 32-layer backbone can be freed.
    head_norm = nn.RMSNorm(hidden_size, eps=getattr(final_norm, "eps", 1e-6), dtype=dtype).to(device)
    with torch.no_grad():
        head_norm.weight.copy_(final_norm.weight)
    head_proj = nn.Linear(hidden_size, lm_head.out_features, bias=False, dtype=dtype).to(device)
    with torch.no_grad():
        head_proj.weight.copy_(lm_head.weight)

    adapter = FLFTResidualAdapter(hidden_size=hidden_size, rank=adapter_rank, dtype=dtype).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)

    with tempfile.TemporaryDirectory(prefix="flft_v2a_") as tmpdir:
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

        # Epoch 1: Capture final layer hidden states.
        mon_e1 = ResourceMonitor(interval_sec=1.0, poll_gpu_util=True)
        mon_e1.start()
        t0 = time.perf_counter()
        cap: Dict[str, torch.Tensor] = {}

        def _hook(_m: nn.Module, _i: Any, o: Any) -> None:
            cap["h"] = _extract_tensor(o).detach()

        h = layers[last_idx].register_forward_hook(_hook)
        loss_sum, steps = 0.0, 0
        try:
            for batch in make_batches(train_items, batch_size=batch_size, shuffle=True, seed=seed):
                cap.clear()
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.inference_mode():
                    model.model(input_ids=ids, attention_mask=mask) if hasattr(model, "model") else model(input_ids=ids, attention_mask=mask)
                h_raw = cap["h"]
                store.write_shard({last_idx: h_raw}, labels=labels, attention_mask=mask)

                optimizer.zero_grad(set_to_none=True)
                logits = head_proj(head_norm(adapter(h_raw.clone().detach())))
                loss = _lm_loss(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.detach().item())
                steps += 1
        finally:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e1 = time.perf_counter() - t0
        res_e1 = mon_e1.stop()
        loss_e1 = loss_sum / max(steps, 1)

        # FULLY UNLOAD THE 4B BACKBONE FROM GPU!
        del model, layers, final_norm, lm_head
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Epoch 2: Pure reuse with ONLY head_norm + head_proj + adapter on GPU!
        mon_e2 = ResourceMonitor(interval_sec=0.5, poll_gpu_util=True)
        mon_e2.start()
        t1 = time.perf_counter()
        loss_sum, steps = 0.0, 0
        adapter.train()
        for cbatch in store.iter_shards(layers=[last_idx], device=device, target_dtype=dtype, shuffle=True, seed=seed + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = head_proj(head_norm(adapter(cbatch.hidden_states[last_idx])))
            assert cbatch.labels is not None
            loss = _lm_loss(logits, cbatch.labels)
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

    print(
        f"[V2-A] E1: {dt_e1:.2f}s loss={loss_e1:.4f} peak_gpu={res_e1.peak_gpu_alloc_mb:.1f}MB | "
        f"E2 (UNLOADED): {dt_e2:.2f}s ({tokens_per_epoch / max(dt_e2, 1e-6):.1f} tok/s) "
        f"loss={loss_e2:.4f} peak_gpu={res_e2.peak_gpu_alloc_mb:.1f}MB!"
    )

    del head_norm, head_proj, adapter, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": "FLFT_V2A_Unload",
        "epoch1_sec": round(dt_e1, 3),
        "epoch2_sec": round(dt_e2, 3),
        "epoch2_tok_per_sec": round(tokens_per_epoch / max(dt_e2, 1e-6), 1),
        "loss_e1": round(loss_e1, 4),
        "loss_e2": round(loss_e2, 4),
        "e1_peak_gpu_alloc_mb": res_e1.peak_gpu_alloc_mb,
        "e2_peak_gpu_alloc_mb": res_e2.peak_gpu_alloc_mb,
        "e2_peak_gpu_reserved_mb": res_e2.peak_gpu_reserved_mb,
        "e2_peak_sys_ram_gb": res_e2.peak_sys_ram_gb,
        "vram_reduction_pct": round(100.0 * (1.0 - res_e2.peak_gpu_alloc_mb / max(res_e1.peak_gpu_alloc_mb, 1e-6)), 1),
    }


# ---------------------------------------------------------------------------
# V2-B: Last-K Block Unfreeze via Epoch-Split Reuse
# ---------------------------------------------------------------------------


def run_v2_last_k(
    model_path: str,
    tokenizer: Any,
    train_items: List[Dict[str, torch.Tensor]],
    eval_items: List[Dict[str, torch.Tensor]],
    batch_size: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    last_k: int = 2,
    cache_quant: str = "int8_per_token",
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n=== [V2-B] Last-{last_k} Block Unfreeze (Epoch-Split Reuse) ===")
    model, _ = load_base_model(model_path, dtype=dtype, device=device, use_4bit=False)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False

    layers, final_norm, lm_head = get_text_backbone_and_head(model)
    num_layers = len(layers)
    cap_idx = num_layers - last_k - 1
    active_indices = list(range(num_layers - last_k, num_layers))
    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)

    eval_before = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)

    # Unfreeze ONLY the last K blocks (no full 32-layer backprop!).
    trainable_params: List[nn.Parameter] = []
    for idx in active_indices:
        for p in layers[idx].parameters():
            p.requires_grad = True
            trainable_params.append(p)
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"[V2-B] Unfreezing layers {active_indices} ({trainable_count:,} / {total_count:,} = {100 * trainable_count / total_count:.2f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    mon = ResourceMonitor(interval_sec=1.0, poll_gpu_util=True)
    mon.start()

    with tempfile.TemporaryDirectory(prefix="flft_v2b_") as tmpdir:
        store = ActivationCacheStore(
            CacheConfig(
                cache_dir=tmpdir,
                quant_format=cache_quant,  # type: ignore[arg-type]
                backend="safetensors",
                capture_layers=[cap_idx],
                save_labels=True,
                save_attention_mask=True,
            )
        )

        # Epoch 1: Capture layer (num_layers - last_k - 1) forward-only, then update last K layers.
        t0 = time.perf_counter()
        cap: Dict[str, torch.Tensor] = {}

        def _hook(_m: nn.Module, _i: Any, o: Any) -> None:
            cap["h"] = _extract_tensor(o).detach()

        h = layers[cap_idx].register_forward_hook(_hook)
        loss_sum, steps = 0.0, 0
        try:
            for batch in make_batches(train_items, batch_size=batch_size, shuffle=True, seed=seed):
                cap.clear()
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.inference_mode():
                    model.model(input_ids=ids, attention_mask=mask) if hasattr(model, "model") else model(input_ids=ids, attention_mask=mask)
                h_mid = cap["h"]
                store.write_shard({cap_idx: h_mid}, labels=labels, attention_mask=mask)

                optimizer.zero_grad(set_to_none=True)
                pos_ids = torch.arange(h_mid.shape[1], device=device).unsqueeze(0).expand(h_mid.shape[0], -1)
                pos_emb = _compute_rotary_embeddings(model, h_mid, pos_ids)
                cur = h_mid.clone().detach()
                for idx in active_indices:
                    kwargs: Dict[str, Any] = {"use_cache": False}
                    if pos_emb is not None:
                        kwargs["position_embeddings"] = pos_emb
                    out = layers[idx](cur, **kwargs)
                    cur = _extract_tensor(out)
                logits = lm_head(final_norm(cur))
                loss = _lm_loss(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                loss_sum += float(loss.detach().item())
                steps += 1
        finally:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e1 = time.perf_counter() - t0
        loss_e1 = loss_sum / max(steps, 1)

        # Epoch 2: Skip first (32 - K) layers completely!
        t1 = time.perf_counter()
        loss_sum, steps = 0.0, 0
        for cbatch in store.iter_shards(layers=[cap_idx], device=device, target_dtype=dtype, shuffle=True, seed=seed + 1):
            optimizer.zero_grad(set_to_none=True)
            cur = cbatch.hidden_states[cap_idx]
            pos_ids = torch.arange(cur.shape[1], device=device).unsqueeze(0).expand(cur.shape[0], -1)
            pos_emb = _compute_rotary_embeddings(model, cur, pos_ids)
            for idx in active_indices:
                kwargs = {"use_cache": False}
                if pos_emb is not None:
                    kwargs["position_embeddings"] = pos_emb
                out = layers[idx](cur, **kwargs)
                cur = _extract_tensor(out)
            logits = lm_head(final_norm(cur))
            assert cbatch.labels is not None
            loss = _lm_loss(logits, cbatch.labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            steps += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_e2 = time.perf_counter() - t1
        loss_e2 = loss_sum / max(steps, 1)

    res = mon.stop()
    eval_after = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)
    gen = sample_generation(model, tokenizer, device=device)

    print(
        f"[V2-B] E1: {dt_e1:.2f}s loss={loss_e1:.4f} | E2 (reuse): {dt_e2:.2f}s "
        f"({tokens_per_epoch / max(dt_e2, 1e-6):.1f} tok/s) loss={loss_e2:.4f} | "
        f"PPL: {eval_before:.3f} -> {eval_after:.3f} | peak_gpu={res.peak_gpu_alloc_mb:.1f}MB"
    )

    del model, optimizer, trainable_params
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": f"FLFT_V2B_Last{last_k}",
        "active_layers": active_indices,
        "trainable_params": trainable_count,
        "epoch1_sec": round(dt_e1, 3),
        "epoch2_sec": round(dt_e2, 3),
        "total_time_sec": round(dt_e1 + dt_e2, 3),
        "epoch2_tok_per_sec": round(tokens_per_epoch / max(dt_e2, 1e-6), 1),
        "loss_e1": round(loss_e1, 4),
        "loss_e2": round(loss_e2, 4),
        "eval_ppl_before": round(eval_before, 3),
        "eval_ppl_after": round(eval_after, 3),
        "ppl_delta": round(eval_after - eval_before, 3),
        "resources": asdict(res),
        "generation": gen,
    }


# ---------------------------------------------------------------------------
# V2-C: Config-Projected Swap (Real Qwen3.5 Full Attention -> LinearAttention)
#       warmed up with pure Local Distillation (no full backprop)
# ---------------------------------------------------------------------------


def run_v2_swap_distill(
    model_path: str,
    train_items: List[Dict[str, torch.Tensor]],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    swap_layer_idx: int = 31,
    steps_limit: int = 60,
) -> Dict[str, Any]:
    print(f"\n=== [V2-C] Config-Projected Swap + Local Distillation (layer {swap_layer_idx}) ===")
    model, _ = load_base_model(model_path, dtype=dtype, device=device, use_4bit=False)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False

    layers, _, _ = get_text_backbone_and_head(model)
    target_block = layers[swap_layer_idx]
    src_attn = getattr(target_block, "self_attn")
    src_norm = getattr(target_block, "input_layernorm")

    # Infer canonical AttentionSpec directly from Qwen3.5 layer.
    q_proj = src_attn.q_proj
    k_proj = src_attn.k_proj
    v_proj = src_attn.v_proj
    o_proj = src_attn.o_proj
    head_dim = int(getattr(src_attn, "head_dim", 256))
    hidden_size = int(o_proj.out_features)
    # Qwen3.5 full_attention may have attn_output_gate (q_proj outputs 2 * num_heads * head_dim).
    q_out = int(q_proj.out_features)
    text_cfg = getattr(model.config, "text_config", model.config)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 16))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 4))
    has_q_gate = (q_out == 2 * num_heads * head_dim)

    spec = AttentionSpec(
        arch_type="gqa",
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        bias=False,
    )
    print(
        f"[V2-C] Extracted AttentionSpec from layer {swap_layer_idx}: "
        f"H={hidden_size}, heads={num_heads}, kv={num_kv_heads}, D={head_dim}, q_gate={has_q_gate}"
    )

    # Construct heterogeneous LinearAttention and transfer Q/K/V/O weights!
    student = LinearAttention(spec).to(device=device, dtype=dtype)
    with torch.no_grad():
        if has_q_gate:
            # First half of q_proj corresponds to query; second half is output gate.
            student.q_proj.weight.copy_(q_proj.weight[: num_heads * head_dim, :])
        else:
            student.q_proj.weight.copy_(q_proj.weight)
        student.k_proj.weight.copy_(k_proj.weight)
        student.v_proj.weight.copy_(v_proj.weight)
        student.o_proj.weight.copy_(o_proj.weight)

    # Capture teacher (normed input -> real self_attn output) pairs forward-only.
    teacher_pairs: List[tuple[torch.Tensor, torch.Tensor]] = []
    cap: Dict[str, torch.Tensor] = {}

    def _pre_hook(_m: nn.Module, inp: Any, kwargs: Dict[str, Any]) -> None:
        t = inp[0] if inp else kwargs.get("hidden_states")
        cap["x"] = t.detach().cpu()

    def _post_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
        cap["y"] = _extract_tensor(out).detach().cpu()

    h1 = src_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h2 = src_attn.register_forward_hook(_post_hook)
    try:
        with torch.inference_mode():
            for batch in make_batches(train_items[:steps_limit], batch_size=batch_size, shuffle=False):
                cap.clear()
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                model.model(input_ids=ids, attention_mask=mask) if hasattr(model, "model") else model(input_ids=ids, attention_mask=mask)
                teacher_pairs.append((cap["x"], cap["y"]))
    finally:
        h1.remove()
        h2.remove()

    # Unload entire 4B backbone before local distillation!
    del model, layers, target_block, src_attn, src_norm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run pure local distillation (cosine + MSE alignment) over 3 quick passes.
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    pass_losses: List[float] = []
    pass_cos: List[float] = []
    for p in range(3):
        ls, cs = 0.0, 0.0
        for x_cpu, y_cpu in teacher_pairs:
            x = x_cpu.to(device, dtype=dtype)
            y = y_cpu.to(device, dtype=dtype)
            opt.zero_grad(set_to_none=True)
            pred = student(x)
            loss = default_distill_loss(pred.float(), y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            ls += float(loss.detach().item())
            cos = F.cosine_similarity(pred.float().reshape(-1, hidden_size), y.float().reshape(-1, hidden_size), dim=-1).mean()
            cs += float(cos.detach().item())
        pass_losses.append(round(ls / len(teacher_pairs), 4))
        pass_cos.append(round(cs / len(teacher_pairs), 4))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0

    print(
        f"[V2-C] Local distill (3 passes, {len(teacher_pairs)} batches) in {dt:.2f}s | "
        f"loss: {pass_losses} | cosine_sim: {pass_cos}"
    )

    del student, opt, teacher_pairs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": "FLFT_V2C_SwapDistill",
        "swap_layer_idx": swap_layer_idx,
        "src_arch": "gqa" + ("_gated" if has_q_gate else ""),
        "dst_arch": "linear_attention",
        "spec": asdict(spec),
        "distill_batches": len(train_items[:steps_limit]),
        "distill_time_sec": round(dt, 3),
        "pass_losses": pass_losses,
        "pass_cosine_sim": pass_cos,
        "peak_gpu_alloc_mb": round(peak_mb, 1),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    model_path = find_local_model_path("Qwen/Qwen3.5-4B-Base")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_items, eval_items = load_sft_samples(
        num_train=100,
        num_eval=20,
        tokenizer=tokenizer,
        max_seq_len=256,
        seed=42,
    )

    v2_results: Dict[str, Any] = {
        "meta": {
            "model": "Qwen/Qwen3.5-4B-Base",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "num_train": 100,
            "num_eval": 20,
            "max_seq_len": 256,
            "batch_size": 1,
        }
    }

    v2_results["v2a_unload"] = run_v2_unload(
        model_path, tokenizer, train_items, eval_items, batch_size=1, lr=5e-4, device=device, dtype=dtype
    )
    v2_results["v2b_last2"] = run_v2_last_k(
        model_path, tokenizer, train_items, eval_items, batch_size=1, lr=5e-5, device=device, dtype=dtype, last_k=2
    )
    v2_results["v2c_swap"] = run_v2_swap_distill(
        model_path, train_items, batch_size=1, device=device, dtype=dtype, swap_layer_idx=31, steps_limit=40
    )

    out_path = Path("experiments/results_v2.json")
    out_path.write_text(json.dumps(v2_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved all V2 results to: {out_path}")


if __name__ == "__main__":
    main()
