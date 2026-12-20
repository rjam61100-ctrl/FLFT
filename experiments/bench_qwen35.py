"""Fair benchmark harness: LoRA/QLoRA vs FLFT(V1) on Qwen3.5-4B-Base.

Monitors GPU memory (ROCm/CUDA), system RAM (important for unified memory),
and Windows GPU engine utilization in a background thread.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flft.cache.store import ActivationCacheStore
from flft.config import CacheConfig, PolicyConfig
from flft.router.policy import DynamicLocalFreezeRouter, PolicyContext

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


# ---------------------------------------------------------------------------
# Resource Monitor (GPU VRAM + Unified System RAM + Windows GPU Utilization)
# ---------------------------------------------------------------------------


@dataclass
class ResourceSummary:
    peak_gpu_alloc_mb: float = 0.0
    peak_gpu_reserved_mb: float = 0.0
    peak_sys_ram_gb: float = 0.0
    avg_sys_ram_gb: float = 0.0
    peak_gpu_util_pct: Optional[float] = None
    avg_gpu_util_pct: Optional[float] = None
    samples: int = 0


def _sample_win_gpu_util() -> Optional[float]:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | "
                "Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        ).strip()
        if not out:
            return None
        val = float(out)
        return min(max(val, 0.0), 100.0)
    except Exception:
        return None


class ResourceMonitor:
    def __init__(self, interval_sec: float = 1.0, poll_gpu_util: bool = True) -> None:
        self.interval_sec = interval_sec
        self.poll_gpu_util = poll_gpu_util
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ram_samples: List[float] = []
        self._gpu_util_samples: List[float] = []

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()
        self._ram_samples.clear()
        self._gpu_util_samples.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if _HAS_PSUTIL:
                self._ram_samples.append(psutil.virtual_memory().used / (1024**3))
            if self.poll_gpu_util:
                u = _sample_win_gpu_util()
                if u is not None:
                    self._gpu_util_samples.append(u)
            self._stop.wait(self.interval_sec)

    def stop(self) -> ResourceSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        peak_alloc = 0.0
        peak_res = 0.0
        if torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
            peak_res = torch.cuda.max_memory_reserved() / (1024**2)
        if _HAS_PSUTIL and not self._ram_samples:
            self._ram_samples.append(psutil.virtual_memory().used / (1024**3))
        summary = ResourceSummary(
            peak_gpu_alloc_mb=round(peak_alloc, 1),
            peak_gpu_reserved_mb=round(peak_res, 1),
            peak_sys_ram_gb=round(max(self._ram_samples), 2) if self._ram_samples else 0.0,
            avg_sys_ram_gb=round(sum(self._ram_samples) / len(self._ram_samples), 2) if self._ram_samples else 0.0,
            peak_gpu_util_pct=round(max(self._gpu_util_samples), 1) if self._gpu_util_samples else None,
            avg_gpu_util_pct=round(sum(self._gpu_util_samples) / len(self._gpu_util_samples), 1) if self._gpu_util_samples else None,
            samples=len(self._ram_samples),
        )
        return summary


# ---------------------------------------------------------------------------
# Dataset loading (strictly fair shared subset)
# ---------------------------------------------------------------------------


def find_cached_dataset_files() -> List[str]:
    pattern = str(
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--OysterCoreAI--SFT-General-Japanese-60K"
        / "snapshots"
        / "*"
        / "data"
        / "train-*.jsonl"
    )
    return sorted(glob.glob(pattern))


def load_sft_samples(
    num_train: int,
    num_eval: int,
    tokenizer: Any,
    max_seq_len: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    files = find_cached_dataset_files()
    if not files:
        raise FileNotFoundError("Cached OysterCoreAI/SFT-General-Japanese-60K jsonl files not found.")

    needed = num_train + num_eval
    rows: List[Tuple[str, str]] = []
    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages", [])
                user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), None)
                asst_msg = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
                if user_msg and asst_msg:
                    rows.append((user_msg, asst_msg))
                if len(rows) >= needed:
                    break
        if len(rows) >= needed:
            break

    if len(rows) < needed:
        raise RuntimeError(f"Requested {needed} samples but only found {len(rows)}.")

    # Deterministic shuffle for reproducibility.
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(len(rows), generator=g).tolist()
    rows = [rows[i] for i in perm]

    def tokenize_pair(user_text: str, asst_text: str) -> Dict[str, torch.Tensor]:
        prompt = f"### 質問:\n{user_text.strip()}\n\n### 回答:\n"
        full = prompt + asst_text.strip()
        p_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_seq_len // 2)["input_ids"]
        f_enc = tokenizer(
            full,
            add_special_tokens=True,
            truncation=True,
            max_length=max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = f_enc["input_ids"][0]
        attention_mask = f_enc["attention_mask"][0]
        labels = input_ids.clone()
        labels[: len(p_ids)] = -100
        labels[attention_mask == 0] = -100
        # Ensure at least one supervised token exists.
        if (labels != -100).sum().item() == 0:
            labels[-1] = input_ids[-1]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    train_items = [tokenize_pair(u, a) for u, a in rows[:num_train]]
    eval_items = [tokenize_pair(u, a) for u, a in rows[num_train:needed]]
    return train_items, eval_items


def make_batches(
    items: List[Dict[str, torch.Tensor]],
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
) -> List[Dict[str, torch.Tensor]]:
    idxs = list(range(len(items)))
    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed)
        idxs = [idxs[i] for i in torch.randperm(len(idxs), generator=g).tolist()]
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(idxs), batch_size):
        chunk = [items[i] for i in idxs[start : start + batch_size]]
        batches.append(
            {
                "input_ids": torch.stack([c["input_ids"] for c in chunk], dim=0),
                "attention_mask": torch.stack([c["attention_mask"] for c in chunk], dim=0),
                "labels": torch.stack([c["labels"] for c in chunk], dim=0),
            }
        )
    return batches


# ---------------------------------------------------------------------------
# Model helpers (works cleanly on Qwen3.5-4B-Base)
# ---------------------------------------------------------------------------


def find_local_model_path(model_id: str) -> str:
    safe_name = "models--" + model_id.replace("/", "--")
    snaps = sorted(
        glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / safe_name / "snapshots" / "*"))
    )
    if snaps:
        return snaps[-1]
    return model_id


def get_text_backbone_and_head(model: nn.Module) -> Tuple[nn.ModuleList, nn.Module, nn.Module]:
    """Locate (layers, final_norm, lm_head) on Qwen3.5 or standard CausalLM."""
    lm_head = getattr(model, "lm_head", None)
    # Qwen3_5ForConditionalGeneration stores language model under model.model.language_model
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        lm = inner.language_model
    else:
        lm = inner
    layers = getattr(lm, "layers")
    norm = getattr(lm, "norm")
    if lm_head is None:
        raise AttributeError(f"Could not find lm_head on {type(model).__name__}")
    return layers, norm, lm_head


def compute_eval_ppl(
    model: nn.Module,
    eval_items: List[Dict[str, torch.Tensor]],
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in make_batches(eval_items, batch_size=batch_size, shuffle=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            valid = (labels[:, 1:] != -100).sum().item()
            total_nll += float(out.loss.item()) * max(valid, 1)
            total_tokens += max(valid, 1)
    mean_nll = total_nll / max(total_tokens, 1)
    return float(math.exp(min(mean_nll, 20.0)))


def sample_generation(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    prompt: str = "### 質問:\n日本の四季の特徴を簡潔に教えてください。\n\n### 回答:\n",
    max_new_tokens: int = 64,
) -> Dict[str, Any]:
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {
        "new_tokens": int(gen_ids.shape[0]),
        "elapsed_sec": round(elapsed, 3),
        "tokens_per_sec": round(int(gen_ids.shape[0]) / max(elapsed, 1e-6), 2),
        "text": text[:300],
    }


def load_base_model(model_path: str, dtype: torch.dtype, device: torch.device, use_4bit: bool = False):
    from transformers import AutoModelForCausalLM

    kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
    }
    quant_mode = str(dtype).replace("torch.", "")
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs["device_map"] = {"": 0}
            quant_mode = "nf4_4bit"
        except Exception as exc:
            print(f"[WARN] bitsandbytes 4-bit unavailable ({exc}); falling back to {quant_mode}.")
            use_4bit = False

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if not use_4bit:
        model.to(device)
    return model, quant_mode


# ---------------------------------------------------------------------------
# Results dataclass
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    method: str
    quant_mode: str
    num_train: int
    num_eval: int
    max_seq_len: int
    batch_size: int
    epochs: int
    epoch_times_sec: List[float] = field(default_factory=list)
    epoch_losses: List[float] = field(default_factory=list)
    total_time_sec: float = 0.0
    total_tokens: int = 0
    tokens_per_sec_e1: float = 0.0
    tokens_per_sec_e2: float = 0.0
    trainable_params: int = 0
    total_params: int = 0
    eval_ppl_before: float = 0.0
    eval_ppl_after: float = 0.0
    generation: Dict[str, Any] = field(default_factory=dict)
    resources: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Baseline: QLoRA / LoRA
# ---------------------------------------------------------------------------


def run_lora_baseline(
    model_path: str,
    tokenizer: Any,
    train_items: List[Dict[str, torch.Tensor]],
    eval_items: List[Dict[str, torch.Tensor]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    use_4bit: bool,
    lora_r: int = 16,
    seed: int = 42,
) -> RunResult:
    from peft import LoraConfig, get_peft_model

    print("\n=== [BASELINE] Loading model for LoRA/QLoRA ===")
    model, quant_mode = load_base_model(model_path, dtype=dtype, device=device, use_4bit=use_4bit)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    eval_before = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)
    print(f"[BASELINE] Eval PPL before: {eval_before:.3f} (quant={quant_mode})")

    # Apply LoRA to attention & MLP projections present in Qwen3.5 text layers.
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[BASELINE] Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    monitor = ResourceMonitor(interval_sec=1.0, poll_gpu_util=True)
    monitor.start()

    epoch_times: List[float] = []
    epoch_losses: List[float] = []
    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)

    t_all = time.perf_counter()
    for ep in range(epochs):
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for batch in make_batches(train_items, batch_size=batch_size, shuffle=True, seed=seed + ep):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            steps += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(steps, 1)
        epoch_times.append(round(dt, 3))
        epoch_losses.append(round(avg_loss, 4))
        print(f"[BASELINE] Epoch {ep + 1}/{epochs}: time={dt:.2f}s loss={avg_loss:.4f} tok/s={tokens_per_epoch / max(dt, 1e-6):.1f}")

    total_time = time.perf_counter() - t_all
    res = monitor.stop()
    eval_after = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)
    gen = sample_generation(model, tokenizer, device=device)

    result = RunResult(
        method="QLoRA" if quant_mode == "nf4_4bit" else "LoRA_bf16",
        quant_mode=quant_mode,
        num_train=len(train_items),
        num_eval=len(eval_items),
        max_seq_len=int(train_items[0]["input_ids"].shape[0]),
        batch_size=batch_size,
        epochs=epochs,
        epoch_times_sec=epoch_times,
        epoch_losses=epoch_losses,
        total_time_sec=round(total_time, 3),
        total_tokens=tokens_per_epoch * epochs,
        tokens_per_sec_e1=round(tokens_per_epoch / max(epoch_times[0], 1e-6), 1),
        tokens_per_sec_e2=round(tokens_per_epoch / max(epoch_times[1], 1e-6), 1) if len(epoch_times) > 1 else 0.0,
        trainable_params=trainable,
        total_params=total,
        eval_ppl_before=round(eval_before, 3),
        eval_ppl_after=round(eval_after, 3),
        generation=gen,
        resources=asdict(res),
    )

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# FLFT (V1): Epoch-Split Reuse + Tail Residual Adapter + Rule-Based Router
# ---------------------------------------------------------------------------


class FLFTResidualAdapter(nn.Module):
    """Low-rank bottleneck residual adapter applied on cached final hidden states."""

    def __init__(self, hidden_size: int, rank: int = 64, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, dtype=dtype)
        self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.act = nn.SiLU()
        self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(self.norm(h))))


def run_flft_v1(
    model_path: str,
    tokenizer: Any,
    train_items: List[Dict[str, torch.Tensor]],
    eval_items: List[Dict[str, torch.Tensor]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    adapter_rank: int = 64,
    quant_format: str = "bf16",
    seed: int = 42,
) -> RunResult:
    print("\n=== [FLFT V1] Loading model ===")
    model, quant_mode = load_base_model(model_path, dtype=dtype, device=device, use_4bit=False)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False

    layers, final_norm, lm_head = get_text_backbone_and_head(model)
    hidden_size = int(lm_head.in_features)
    last_layer_idx = len(layers) - 1

    eval_before = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)
    print(f"[FLFT V1] Eval PPL before: {eval_before:.3f} (layers={len(layers)}, cache_quant={quant_format})")

    adapter = FLFTResidualAdapter(hidden_size=hidden_size, rank=adapter_rank, dtype=dtype).to(device)
    trainable = sum(p.numel() for p in adapter.parameters())
    total = sum(p.numel() for p in model.parameters()) + trainable
    print(f"[FLFT V1] Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    router = DynamicLocalFreezeRouter(
        PolicyConfig(max_vram_ratio=0.90, unfreeze_every_n=0, stall_patience=8, cooldown_steps=8),
        default_layers=[last_layer_idx],
    )

    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)
    epoch_times: List[float] = []
    epoch_losses: List[float] = []
    cache_bytes = 0

    monitor = ResourceMonitor(interval_sec=1.0, poll_gpu_util=True)
    monitor.start()
    t_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="flft_qwen35_") as tmpdir:
        store = ActivationCacheStore(
            CacheConfig(
                cache_dir=tmpdir,
                quant_format=quant_format,  # type: ignore[arg-type]
                backend="safetensors",
                capture_layers=[last_layer_idx],
                save_labels=True,
                save_attention_mask=True,
            )
        )

        # ---- Epoch 1: Forward-only capture + immediate adapter update ----
        t0 = time.perf_counter()
        model.eval()
        adapter.train()
        captured_buf: Dict[str, torch.Tensor] = {}

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            captured_buf["h"] = t.detach()

        handle = layers[last_layer_idx].register_forward_hook(_hook)
        loss_sum = 0.0
        steps = 0
        try:
            for batch in make_batches(train_items, batch_size=batch_size, shuffle=True, seed=seed):
                captured_buf.clear()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.inference_mode():
                    model.model(input_ids=input_ids, attention_mask=attention_mask) if hasattr(model, "model") else model(input_ids=input_ids, attention_mask=attention_mask)
                h_raw = captured_buf["h"]
                store.write_shard(
                    hidden_states={last_layer_idx: h_raw},
                    labels=labels,
                    attention_mask=attention_mask,
                )

                # Epoch 1 also updates the adapter once per batch (fair 2-epoch optimization).
                optimizer.zero_grad(set_to_none=True)
                h_in = h_raw.clone().detach()
                h_out = final_norm(adapter(h_in))
                logits = lm_head(h_out)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.detach().item())
                steps += 1
        finally:
            handle.remove()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(steps, 1)
        epoch_times.append(round(dt, 3))
        epoch_losses.append(round(avg_loss, 4))
        cache_bytes = sum(p.stat().st_size for p in Path(tmpdir).glob("*") if p.is_file())
        print(f"[FLFT V1] Epoch 1/{epochs} (capture+train): time={dt:.2f}s loss={avg_loss:.4f} tok/s={tokens_per_epoch / max(dt, 1e-6):.1f} cache={cache_bytes / (1024**2):.1f}MB")

        # ---- Epoch 2+: Pure Frozen-Local Reuse (zero backbone forward/backward) ----
        global_step = steps
        unfreeze_triggers = 0
        for ep in range(1, epochs):
            adapter.train()
            t0 = time.perf_counter()
            loss_sum = 0.0
            steps = 0
            for cbatch in store.iter_shards(layers=[last_layer_idx], device=device, target_dtype=dtype, shuffle=True, seed=seed + ep):
                h_in = cbatch.hidden_states[last_layer_idx]
                labels = cbatch.labels
                assert labels is not None
                optimizer.zero_grad(set_to_none=True)
                h_out = final_norm(adapter(h_in))
                logits = lm_head(h_out)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                lv = float(loss.detach().item())
                loss_sum += lv
                steps += 1
                global_step += 1
                dec = router.decide(PolicyContext(epoch=ep, step=global_step, loss=lv))
                if dec.should_unfreeze:
                    unfreeze_triggers += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            avg_loss = loss_sum / max(steps, 1)
            epoch_times.append(round(dt, 3))
            epoch_losses.append(round(avg_loss, 4))
            print(f"[FLFT V1] Epoch {ep + 1}/{epochs} (reuse): time={dt:.2f}s loss={avg_loss:.4f} tok/s={tokens_per_epoch / max(dt, 1e-6):.1f}")

    total_time = time.perf_counter() - t_all
    res = monitor.stop()

    # Evaluate PPL with adapter attached cleanly to final_norm input via forward pre-hook.
    adapter.eval()
    hook_handle = final_norm.register_forward_pre_hook(lambda _m, inp: (adapter(inp[0]),) + inp[1:])
    try:
        eval_after = compute_eval_ppl(model, eval_items, batch_size=batch_size, device=device)
        gen = sample_generation(model, tokenizer, device=device)
    finally:
        hook_handle.remove()

    result = RunResult(
        method="FLFT_V1",
        quant_mode=f"{quant_mode}+cache:{quant_format}",
        num_train=len(train_items),
        num_eval=len(eval_items),
        max_seq_len=int(train_items[0]["input_ids"].shape[0]),
        batch_size=batch_size,
        epochs=epochs,
        epoch_times_sec=epoch_times,
        epoch_losses=epoch_losses,
        total_time_sec=round(total_time, 3),
        total_tokens=tokens_per_epoch * epochs,
        tokens_per_sec_e1=round(tokens_per_epoch / max(epoch_times[0], 1e-6), 1),
        tokens_per_sec_e2=round(tokens_per_epoch / max(epoch_times[1], 1e-6), 1) if len(epoch_times) > 1 else 0.0,
        trainable_params=trainable,
        total_params=total,
        eval_ppl_before=round(eval_before, 3),
        eval_ppl_after=round(eval_after, 3),
        generation=gen,
        resources=asdict(res),
        extra={
            "cache_size_mb": round(cache_bytes / (1024**2), 2),
            "router_unfreeze_triggers": unfreeze_triggers,
        },
    )

    del model, adapter, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair QLoRA/LoRA vs FLFT(V1) benchmark on Qwen3.5-4B-Base")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B-Base")
    parser.add_argument("--num-train", type=int, default=100)
    parser.add_argument("--num-eval", type=int, default=20)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--lr-flft", type=float, default=5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--adapter-rank", type=int, default=64)
    parser.add_argument("--cache-quant", default="int8_per_token")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--only", choices=["both", "lora", "flft"], default="both")
    parser.add_argument("--out", default="experiments/results.json")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    model_path = find_local_model_path(args.model)

    print(f"Device: {device} | CUDA/HIP: {torch.cuda.is_available()} | Model: {model_path}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_items, eval_items = load_sft_samples(
        num_train=args.num_train,
        num_eval=args.num_eval,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        seed=42,
    )
    print(f"Loaded {len(train_items)} train / {len(eval_items)} eval samples (max_seq_len={args.max_seq_len})")

    results: Dict[str, Any] = {
        "meta": {
            "model": args.model,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "num_train": args.num_train,
            "num_eval": args.num_eval,
            "max_seq_len": args.max_seq_len,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
        },
        "runs": {},
    }

    if args.only in ("both", "lora"):
        r_lora = run_lora_baseline(
            model_path=model_path,
            tokenizer=tokenizer,
            train_items=train_items,
            eval_items=eval_items,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr_lora,
            device=device,
            dtype=dtype,
            use_4bit=args.use_4bit,
            lora_r=args.lora_r,
        )
        results["runs"]["baseline"] = asdict(r_lora)

    if args.only in ("both", "flft"):
        r_flft = run_flft_v1(
            model_path=model_path,
            tokenizer=tokenizer,
            train_items=train_items,
            eval_items=eval_items,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr_flft,
            device=device,
            dtype=dtype,
            adapter_rank=args.adapter_rank,
            quant_format=args.cache_quant,
        )
        results["runs"]["flft"] = asdict(r_flft)

    if "baseline" in results["runs"] and "flft" in results["runs"]:
        b = results["runs"]["baseline"]
        f = results["runs"]["flft"]
        results["comparison"] = {
            "speedup_total": round(b["total_time_sec"] / max(f["total_time_sec"], 1e-6), 2),
            "speedup_epoch2": round(b["epoch_times_sec"][1] / max(f["epoch_times_sec"][1], 1e-6), 2)
            if len(b["epoch_times_sec"]) > 1 and len(f["epoch_times_sec"]) > 1
            else 0.0,
            "gpu_mem_ratio_flft_vs_base": round(
                f["resources"]["peak_gpu_alloc_mb"] / max(b["resources"]["peak_gpu_alloc_mb"], 1e-6), 3
            ),
            "ppl_delta_base": round(b["eval_ppl_after"] - b["eval_ppl_before"], 3),
            "ppl_delta_flft": round(f["eval_ppl_after"] - f["eval_ppl_before"], 3),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results to: {out_path}")
    if "comparison" in results:
        print("Comparison:", json.dumps(results["comparison"], indent=2))


if __name__ == "__main__":
    main()
