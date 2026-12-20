"""FLFT interactive & scriptable CLI (Unsloth-like workflow)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flft.cache.store import ActivationCacheStore
from flft.cli_ui import LiveMetrics, TrainingMonitor, print_flft_gradient, sample_memory_snapshot
from flft.config import CacheConfig
from flft.data import split_and_tokenize
from flft.export import (
    export_gguf,
    export_hf_package,
    inspect_gguf,
    resolve_base_model,
    save_flft_adapter,
)


class FLFTResidualAdapter(nn.Module):
    """Lightweight bottleneck residual adapter trained on cached final hidden states."""

    def __init__(self, hidden_size: int, rank: int = 64, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, dtype=dtype)
        self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.act = nn.SiLU()
        self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(self.norm(h))))


def _locate_lm_components(model: nn.Module) -> Tuple[nn.ModuleList, nn.Module, nn.Module]:
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    layers = getattr(lm, "layers", None)
    norm = getattr(lm, "norm", None)
    if layers is None or norm is None or lm_head is None:
        raise AttributeError(
            f"Unsupported model structure for {type(model).__name__}. "
            "Expected (layers, norm, lm_head)."
        )
    return layers, norm, lm_head


def _lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def _make_batches(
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


def run_train_command(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path, gguf_info = resolve_base_model(args.model, gguf_base_override=args.gguf_base)
    if gguf_info is not None:
        print(
            f"[GGUF] Detected {gguf_info.path} "
            f"(arch={gguf_info.architecture}, tensors={gguf_info.tensor_count}, {gguf_info.file_size_mb:.1f} MB)"
        )
        print(f"[GGUF] Using companion base model for FLFT training: {model_path}")

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[FLFT] Device: {device} | Dtype: {dtype} | Mode: {'V1-LowVRAM' if args.low_vram else 'V1'}")
    print(f"[FLFT] Loading tokenizer & model from: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_items, eval_items = split_and_tokenize(
        dataset_spec=args.dataset,
        tokenizer=tokenizer,
        num_train=args.max_samples,
        num_eval=args.eval_samples,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(
        f"[FLFT] Dataset ready: {len(train_items)} train / {len(eval_items)} eval "
        f"(max_seq_len={args.max_seq_len}, batch_size={args.batch_size})"
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        use_kernels=False,
    ).to(device)
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    layers, final_norm, lm_head = _locate_lm_components(model)
    hidden_size = int(lm_head.in_features)
    last_idx = len(layers) - 1
    batches_e1 = _make_batches(train_items, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    tokens_per_epoch = sum(int(x["attention_mask"].sum().item()) for x in train_items)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    adapter = FLFTResidualAdapter(hidden_size=hidden_size, rank=args.adapter_rank, dtype=dtype).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)

    epoch_summaries: List[Dict[str, Any]] = []
    cache_mb = 0.0

    with tempfile.TemporaryDirectory(prefix="flft_cli_cache_") as tmpdir:
        store = ActivationCacheStore(
            CacheConfig(
                cache_dir=tmpdir,
                quant_format=args.cache_quant,
                backend="safetensors",
                capture_layers=[last_idx],
                save_labels=True,
                save_attention_mask=True,
            )
        )

        with TrainingMonitor(title=f"FLFT {'V1-LowVRAM' if args.low_vram else 'V1'} — {Path(args.model).name}") as mon:
            # -------- Epoch 1: Capture --------
            cap: Dict[str, torch.Tensor] = {}

            def _hook(_m: nn.Module, _i: Any, o: Any) -> None:
                t = o[0] if isinstance(o, (tuple, list)) else o
                cap["h"] = t.detach()

            handle = layers[last_idx].register_forward_hook(_hook)
            t0 = time.perf_counter()
            ema = 0.0
            loss_sum = 0.0
            done_tokens = 0
            try:
                for step_i, batch in enumerate(batches_e1, start=1):
                    cap.clear()
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    with torch.inference_mode():
                        if hasattr(model, "model"):
                            model.model(input_ids=ids, attention_mask=mask)
                        else:
                            model(input_ids=ids, attention_mask=mask)
                    h_raw = cap["h"]
                    store.write_shard({last_idx: h_raw}, labels=labels, attention_mask=mask)

                    loss_val = 0.0
                    if not args.low_vram:
                        adapter.train()
                        optimizer.zero_grad(set_to_none=True)
                        logits = lm_head(final_norm(adapter(h_raw.clone().detach())))
                        loss = _lm_loss(logits, labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                        optimizer.step()
                        loss_val = float(loss.detach().item())
                        loss_sum += loss_val
                        ema = loss_val if step_i == 1 else (0.9 * ema + 0.1 * loss_val)

                    done_tokens += int(mask.sum().item())
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    tps = done_tokens / elapsed
                    eta = (elapsed / step_i) * (len(batches_e1) - step_i)
                    ga, gr, gt, ru, rt = sample_memory_snapshot()
                    mon.update(
                        LiveMetrics(
                            phase="Capture" if args.low_vram else "Cap+Tr",
                            epoch=1,
                            total_epochs=args.epochs,
                            step=step_i,
                            total_steps=len(batches_e1),
                            loss=loss_val,
                            ema_loss=ema,
                            tok_per_sec=tps,
                            eta_sec=eta,
                            gpu_alloc_mb=ga,
                            gpu_reserved_mb=gr,
                            gpu_total_mb=gt,
                            ram_used_gb=ru,
                            ram_total_gb=rt,
                            note=f"cache={args.cache_quant}",
                        ),
                        force_log=(step_i == len(batches_e1)),
                    )
            finally:
                handle.remove()

            dt_e1 = time.perf_counter() - t0
            cache_mb = sum(p.stat().st_size for p in Path(tmpdir).glob("*") if p.is_file()) / (1024**2)
            epoch_summaries.append(
                {
                    "epoch": 1,
                    "phase": "capture" if args.low_vram else "capture+train",
                    "time_sec": round(dt_e1, 3),
                    "tok_per_sec": round(tokens_per_epoch / max(dt_e1, 1e-6), 1),
                    "avg_loss": round(loss_sum / max(len(batches_e1), 1), 4) if not args.low_vram else None,
                }
            )

            # -------- Unload 32-layer backbone in V1-LowVRAM mode --------
            if args.low_vram:
                head_weight = lm_head.weight.detach().clone()
                head_proj = nn.Linear(hidden_size, head_weight.shape[0], bias=False, dtype=dtype, device=device)
                with torch.no_grad():
                    head_proj.weight.copy_(head_weight)
                head_proj.requires_grad_(False)
                del head_weight

                standalone_norm = nn.RMSNorm(
                    hidden_size,
                    eps=getattr(final_norm, "eps", 1e-6),
                    dtype=dtype,
                ).to(device)
                with torch.no_grad():
                    standalone_norm.weight.copy_(final_norm.weight)
                standalone_norm.requires_grad_(False)

                del model, layers, final_norm, lm_head
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                active_norm = standalone_norm
                active_head = head_proj
            else:
                active_norm = final_norm
                active_head = lm_head

            # -------- Epoch 2+: Pure Frozen-Local Reuse --------
            total_shards = store.num_shards
            for ep in range(2, args.epochs + 1):
                adapter.train()
                t_ep = time.perf_counter()
                loss_sum = 0.0
                ema = 0.0
                done_tokens = 0
                for step_i, cbatch in enumerate(
                    store.iter_shards(
                        layers=[last_idx],
                        device=device,
                        target_dtype=dtype,
                        shuffle=True,
                        seed=args.seed + ep,
                    ),
                    start=1,
                ):
                    h_in = cbatch.hidden_states[last_idx]
                    labels = cbatch.labels
                    assert labels is not None
                    optimizer.zero_grad(set_to_none=True)
                    logits = active_head(active_norm(adapter(h_in)))
                    loss = _lm_loss(logits, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    optimizer.step()

                    loss_val = float(loss.detach().item())
                    loss_sum += loss_val
                    ema = loss_val if step_i == 1 else (0.9 * ema + 0.1 * loss_val)
                    done_tokens += int(cbatch.attention_mask.sum().item()) if cbatch.attention_mask is not None else int(h_in.shape[0] * h_in.shape[1])
                    elapsed = max(time.perf_counter() - t_ep, 1e-6)
                    tps = done_tokens / elapsed
                    eta = (elapsed / step_i) * (total_shards - step_i)
                    ga, gr, gt, ru, rt = sample_memory_snapshot()
                    mon.update(
                        LiveMetrics(
                            phase="Reuse",
                            epoch=ep,
                            total_epochs=args.epochs,
                            step=step_i,
                            total_steps=total_shards,
                            loss=loss_val,
                            ema_loss=ema,
                            tok_per_sec=tps,
                            eta_sec=eta,
                            gpu_alloc_mb=ga,
                            gpu_reserved_mb=gr,
                            gpu_total_mb=gt,
                            ram_used_gb=ru,
                            ram_total_gb=rt,
                            note="backbone_unloaded" if args.low_vram else "backbone_frozen",
                        ),
                        force_log=(step_i == total_shards),
                    )

                dt_ep = time.perf_counter() - t_ep
                epoch_summaries.append(
                    {
                        "epoch": ep,
                        "phase": "reuse",
                        "time_sec": round(dt_ep, 3),
                        "tok_per_sec": round(tokens_per_epoch / max(dt_ep, 1e-6), 1),
                        "avg_loss": round(loss_sum / max(total_shards, 1), 4),
                    }
                )

    peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    out_dir = Path(args.output_dir)
    save_flft_adapter(
        adapter,
        out_dir,
        metadata={
            "base_model": args.model,
            "resolved_model_path": model_path,
            "dataset": args.dataset,
            "hidden_size": hidden_size,
            "adapter_rank": args.adapter_rank,
            "epochs": args.epochs,
            "max_seq_len": args.max_seq_len,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "cache_quant": args.cache_quant,
            "low_vram": args.low_vram,
            "cache_size_mb": round(cache_mb, 2),
            "peak_gpu_alloc_mb": round(peak_gpu_mb, 1),
            "epoch_summaries": epoch_summaries,
        },
    )

    print("\n=== FLFT Training Complete ===")
    print(f"Adapter saved to : {out_dir}")
    print(f"Cache size       : {cache_mb:.1f} MB ({args.cache_quant})")
    if peak_gpu_mb > 0:
        print(f"Peak GPU Alloc   : {peak_gpu_mb:.1f} MB")
    for s in epoch_summaries:
        print(f"  Epoch {s['epoch']} ({s['phase']:<13}): {s['time_sec']:>6.2f}s | {s['tok_per_sec']:>7.1f} tok/s | loss={s['avg_loss']}")

    if args.export in ("hf", "unquantized", "gguf"):
        hf_out = out_dir / "hf_export"
        export_hf_package(model_path, out_dir, hf_out, include_base_weights=True)
        print(f"[Export] Unquantized HF package written to: {hf_out}")
        if args.export == "gguf":
            gguf_out = out_dir / f"model-{args.gguf_quant}.gguf"
            res = export_gguf(hf_out, gguf_out, quant=args.gguf_quant)
            if res["executed"]:
                print(f"[Export] GGUF generated at: {gguf_out}")
            else:
                print(f"[Export] llama.cpp converter not found. Commands saved to: {res['commands_file']}")

    return 0


def run_export_command(args: argparse.Namespace) -> int:
    ad_dir = Path(args.adapter_dir)
    cfg_path = ad_dir / "flft_adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing flft_adapter_config.json in {ad_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_path = args.base_model or cfg.get("resolved_model_path") or cfg.get("base_model")
    out_dir = Path(args.output_dir)

    hf_out = out_dir if args.format in ("hf", "unquantized") else out_dir / "hf_export"
    export_hf_package(str(base_path), ad_dir, hf_out, include_base_weights=True)
    print(f"[Export] Unquantized HF package written to: {hf_out}")

    if args.format == "gguf":
        gguf_out = out_dir / f"model-{args.quant}.gguf"
        res = export_gguf(hf_out, gguf_out, quant=args.quant)
        if res["executed"]:
            print(f"[Export] GGUF generated at: {gguf_out}")
        else:
            print(f"[Export] llama.cpp converter not found. Commands saved to: {res['commands_file']}")
    return 0


def run_inspect_gguf_command(args: argparse.Namespace) -> int:
    info = inspect_gguf(args.path)
    print(json.dumps(asdict(info), indent=2, ensure_ascii=False))
    return 0


def _prompt_path(label: str, must_exist: bool = True) -> str:
    """Prompt for a local path (strips BOM, drag-and-drop quotes, and expands ~)."""
    while True:
        raw = input(label).lstrip("\ufeff").strip().strip('"').strip("'")
        if not raw:
            print("  パスを入力してください。")
            continue
        expanded = Path(raw).expanduser()
        if must_exist and not expanded.exists():
            print(f"  パスが見つかりません: {expanded}")
            continue
        return str(expanded)


def run_wizard() -> int:
    """Interactive Unsloth-like wizard launched when `flft` is run without subcommand."""
    print("Interactive Fine-Tuning Setup (ドラッグ＆ドロップでパス貼り付け可)\n")
    model = _prompt_path("ベースモデルのパス (フォルダ / .safetensors / .gguf): ", must_exist=True)
    gguf_base = None
    if model.lower().endswith(".gguf"):
        gguf_base = _prompt_path("GGUF元ベースモデルのフォルダパス: ", must_exist=True)
    dataset = _prompt_path("データセットのパス (.jsonl / .json / フォルダ): ", must_exist=True)
    max_samples = int(input("学習件数上限 [100]: ").strip() or "100")
    epochs = int(input("エポック数 [2]: ").strip() or "2")
    max_seq_len = int(input("コンテキスト長 [256]: ").strip() or "256")
    lr = float(input("学習率 [5e-4]: ").strip() or "5e-4")
    low_vram_ans = (input("V1-LowVRAM モードを有効にしますか？ (Y/n) [Y]: ").strip() or "y").lower()
    low_vram = low_vram_ans.startswith("y")
    export_fmt = (input("エクスポート形式 (none / unquantized / gguf) [unquantized]: ").strip() or "unquantized").lower()
    if export_fmt == "hf":
        export_fmt = "unquantized"
    gguf_quant = "q8_0"
    if export_fmt == "gguf":
        gguf_quant = (input("GGUF 量子化形式 (bf16 / f16 / q8_0 / q6_k / q5_k_m / q4_k_m / q4_0) [q8_0]: ").strip() or "q8_0").lower()
    output_dir = (input("出力フォルダパス [outputs/flft_run]: ").strip().strip('"').strip("'")) or "outputs/flft_run"

    ns = argparse.Namespace(
        model=model,
        gguf_base=gguf_base,
        dataset=dataset,
        max_samples=max_samples,
        eval_samples=20,
        epochs=epochs,
        max_seq_len=max_seq_len,
        batch_size=1,
        lr=lr,
        adapter_rank=64,
        cache_quant="int8_per_token",
        low_vram=low_vram,
        output_dir=output_dir,
        export=export_fmt,
        gguf_quant=gguf_quant,
        seed=42,
        device="auto",
    )
    return run_train_command(ns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flft",
        description="FLFT — Frozen-Local Fine-Tuning CLI (architecture swap planned for next release)",
    )
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="Run FLFT V1 / V1-LowVRAM fine-tuning with live monitor")
    p_train.add_argument("--model", required=True, help="HF model ID, local dir, or .gguf path")
    p_train.add_argument("--gguf-base", default=None, help="Companion HF base model when --model is a .gguf file")
    p_train.add_argument("--dataset", required=True, help="Local .jsonl/.json path or HF dataset ID")
    p_train.add_argument("--max-samples", type=int, default=100)
    p_train.add_argument("--eval-samples", type=int, default=0)
    p_train.add_argument("--epochs", type=int, default=2)
    p_train.add_argument("--max-seq-len", type=int, default=256)
    p_train.add_argument("--batch-size", type=int, default=1)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--adapter-rank", type=int, default=64)
    p_train.add_argument("--cache-quant", default="int8_per_token", choices=["fp32", "fp16", "bf16", "int8_per_token", "fp8_e4m3fn"])
    p_train.add_argument("--low-vram", action="store_true", help="Unload backbone after Epoch 1 capture (E2 VRAM ~1.7GB on 4B)")
    p_train.add_argument("--output-dir", default="outputs/flft_run")
    p_train.add_argument("--export", choices=["none", "hf", "unquantized", "gguf"], default="none")
    p_train.add_argument("--gguf-quant", default="q8_0", help="GGUF quantization type (e.g. bf16, f16, q8_0, q6_k, q5_k_m, q4_k_m, q4_0)")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="auto")

    p_exp = sub.add_parser("export", help="Export a saved FLFT adapter to HF package or GGUF")
    p_exp.add_argument("--adapter-dir", required=True)
    p_exp.add_argument("--base-model", default=None)
    p_exp.add_argument("--format", choices=["hf", "unquantized", "gguf"], default="unquantized")
    p_exp.add_argument("--quant", default="q8_0", help="GGUF quantization type (e.g. bf16, f16, q8_0, q6_k, q5_k_m, q4_k_m, q4_0)")
    p_exp.add_argument("--output-dir", default="outputs/flft_export")

    p_gguf = sub.add_parser("inspect-gguf", help="Inspect GGUF metadata and tensor counts")
    p_gguf.add_argument("path", help="Path to .gguf file")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    print_flft_gradient()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        return run_wizard()
    if args.command == "train":
        return run_train_command(args)
    if args.command == "export":
        return run_export_command(args)
    if args.command == "inspect-gguf":
        return run_inspect_gguf_command(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
