"""Model / adapter inspection and export helpers (Safetensors, HF, GGUF)."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

try:
    from safetensors.torch import save_file as safetensors_save

    _HAS_SAFETENSORS = True
except ImportError:
    _HAS_SAFETENSORS = False


@dataclass
class GGUFInfo:
    path: str
    version: int
    tensor_count: int
    kv_count: int
    architecture: Optional[str] = None
    model_name: Optional[str] = None
    file_size_mb: float = 0.0
    metadata_preview: Dict[str, Any] | None = None


def inspect_gguf(path: str | Path) -> GGUFInfo:
    """Read header and key metadata from a GGUF file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    size_mb = round(p.stat().st_size / (1024**2), 2)

    try:
        from gguf import GGUFReader

        reader = GGUFReader(str(p))
        kv_map: Dict[str, Any] = {}
        arch = None
        name = None
        for field_name, field in reader.fields.items():
            if field_name == "general.architecture":
                arch = bytes(field.parts[field.data[0]]).decode("utf-8", errors="ignore")
            elif field_name == "general.name":
                name = bytes(field.parts[field.data[0]]).decode("utf-8", errors="ignore")
            if len(kv_map) < 12 and field.data:
                try:
                    raw = bytes(field.parts[field.data[0]]).decode("utf-8", errors="ignore")
                    if raw and all(32 <= ord(c) < 127 for c in raw[:20]):
                        kv_map[field_name] = raw[:80]
                except Exception:
                    pass
        return GGUFInfo(
            path=str(p),
            version=int(reader.field_endian if False else 3),
            tensor_count=len(reader.tensors),
            kv_count=len(reader.fields),
            architecture=arch,
            model_name=name,
            file_size_mb=size_mb,
            metadata_preview=kv_map,
        )
    except Exception:
        # Lightweight pure-stdlib GGUF magic/header reader fallback.
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a valid GGUF file (magic={magic!r})")
            version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        return GGUFInfo(
            path=str(p),
            version=version,
            tensor_count=tensor_count,
            kv_count=kv_count,
            file_size_mb=size_mb,
        )


def _clean_path(raw: str) -> str:
    return raw.strip().strip('"').strip("'")


def _match_cached_model_for_safetensors(sf_path: Path) -> Optional[str]:
    """Find a local HF cache snapshot matching a standalone .safetensors file/folder."""
    import glob
    import re

    # Normalize tokens from the parent folder and file name (e.g. "Qwen3.5 4B" -> ["qwen3", "5", "4b"]).
    hint_text = f"{sf_path.parent.name} {sf_path.stem}".lower()
    hint_tokens = [t for t in re.split(r"[^a-z0-9.]+", hint_text) if t and t not in ("model", "safetensors", "of")]

    model_dirs = sorted(glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / "models--*")))
    best_score = 0
    best_snap: Optional[str] = None

    for mdir in model_dirs:
        snaps = sorted(glob.glob(str(Path(mdir) / "snapshots" / "*")))
        if not snaps:
            continue
        snap = Path(snaps[-1])
        if not (snap / "config.json").exists():
            continue

        name_low = Path(mdir).name.lower()
        score = sum(2 if t in name_low else 0 for t in hint_tokens)
        # Prefer base snapshots with tokenizer.json present.
        if (snap / "tokenizer.json").exists():
            score += 1
        if "base" in name_low and "uncensored" not in hint_text:
            score += 1
        if score > best_score:
            best_score = score
            best_snap = str(snap)

    return best_snap if best_score >= 3 else None


def resolve_base_model(
    model_spec: str,
    gguf_base_override: Optional[str] = None,
) -> tuple[str, Optional[GGUFInfo]]:
    """Resolve local directory, .safetensors file, GGUF path, cached snapshot, or HF model ID.

    Strips surrounding quotes (useful for drag-and-drop paths on Windows).
    When ``model_spec`` points to a ``.safetensors`` file without ``config.json``
    in the same folder, automatically searches local HF cache for the matching
    config/tokenizer snapshot.
    """
    cleaned = _clean_path(model_spec)
    p = Path(cleaned).expanduser()
    if p.suffix.lower() == ".gguf":
        info = inspect_gguf(p)
        if gguf_base_override:
            return resolve_base_model(gguf_base_override)[0], info
        # Try matching general.name against local HF cache or pass through.
        if info.model_name:
            return info.model_name, info
        raise ValueError(
            f"Detected GGUF input ({p.name}, arch={info.architecture}). "
            "Pass --gguf-base <base_model_path_or_id> to specify the matching safetensors base model "
            "for FLFT training (direct dequantized GGUF training is planned for a future release)."
        )

    if p.exists() and p.is_file() and p.suffix.lower() in (".safetensors", ".bin", ".pt"):
        parent = p.parent.resolve()
        if (parent / "config.json").exists():
            return str(parent), None
        matched = _match_cached_model_for_safetensors(p.resolve())
        if matched is not None:
            print(f"[FLFT] '{p.name}' の親フォルダに config.json がないため、一致するローカルキャッシュを自動使用します:")
            print(f"       {matched}")
            return matched, None
        raise ValueError(
            f"'{p.name}' の親フォルダ ({parent}) に config.json / tokenizer.json が見つからず、"
            "一致するローカルキャッシュもありませんでした。\n"
            "config.json 等を含むモデルフォルダのパスを指定してください。"
        )

    if p.exists() and p.is_dir():
        if not (p / "config.json").exists():
            sfs = list(p.glob("*.safetensors"))
            if sfs:
                matched = _match_cached_model_for_safetensors(sfs[0].resolve())
                if matched is not None:
                    print(f"[FLFT] '{p}' に config.json がないため、一致するローカルキャッシュを自動使用します:")
                    print(f"       {matched}")
                    return matched, None
        return str(p.resolve()), None

    # Check local Hugging Face cache snapshots first.
    import glob

    safe = "models--" + cleaned.replace("/", "--")
    snaps = sorted(
        glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / safe / "snapshots" / "*"))
    )
    if snaps:
        return snaps[-1], None

    return cleaned, None


def save_flft_adapter(
    adapter: nn.Module,
    output_dir: str | Path,
    metadata: Dict[str, Any],
) -> Path:
    """Persist FLFT adapter weights (safetensors when available) + config JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()}

    if _HAS_SAFETENSORS:
        weights_path = out / "adapter.safetensors"
        safetensors_save(state, str(weights_path))
    else:
        weights_path = out / "adapter.pt"
        torch.save(state, weights_path)

    cfg = dict(metadata)
    cfg["weights_file"] = weights_path.name
    (out / "flft_adapter_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink when possible to avoid wasting disk space; fallback to copy2."""
    if dst.exists():
        dst.unlink()
    try:
        import os

        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_hf_package(
    base_model_path: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    include_base_weights: bool = True,
) -> Path:
    """Export a self-contained unquantized HF package (+ FLFT adapter weights).

    When ``include_base_weights=True``, also hardlinks/copies base model
    ``*.safetensors`` shards and index JSON so ``output_dir`` contains the full
    unquantized model files ready for immediate use or GGUF conversion.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ad = Path(adapter_dir)

    for fname in ("adapter.safetensors", "adapter.pt", "flft_adapter_config.json"):
        src = ad / fname
        if src.exists():
            shutil.copy2(src, out / fname)

    base = Path(base_model_path)
    copied_weights: List[str] = []
    if base.exists() and base.is_dir():
        for fname in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "generation_config.json",
            "model.safetensors.index.json",
        ):
            src = base / fname
            if src.exists():
                shutil.copy2(src, out / fname)
        if include_base_weights:
            for shard in sorted(base.glob("*.safetensors")):
                _link_or_copy(shard, out / shard.name)
                copied_weights.append(shard.name)

    manifest = {
        "format": "flft-hf-unquantized-package" if copied_weights else "flft-hf-adapter-package",
        "base_model": str(base_model_path),
        "adapter_dir": str(ad),
        "base_weight_files": copied_weights,
        "note": "Attach FLFTResidualAdapter as a pre-hook on final_norm during inference.",
    }
    (out / "flft_export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out


def find_llama_cpp_tools() -> tuple[Optional[str], Optional[str]]:
    """Locate convert_hf_to_gguf.py and llama-quantize on PATH or common dirs."""
    converter = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf")
    quantizer = shutil.which("llama-quantize") or shutil.which("quantize")

    search_roots = [
        Path.home() / ".flft" / "tools" / "llama.cpp",
        Path.cwd() / "llama.cpp",
        Path.home() / "llama.cpp",
    ]
    for root in search_roots:
        if converter is None and (root / "convert_hf_to_gguf.py").exists():
            converter = str(root / "convert_hf_to_gguf.py")
        if quantizer is None:
            for rel in (
                "build/bin/llama-quantize.exe",
                "build/bin/Release/llama-quantize.exe",
                "llama-quantize.exe",
                "llama-quantize",
            ):
                cand = root / rel
                if cand.exists():
                    quantizer = str(cand)
                    break
    return converter, quantizer


def export_gguf(
    hf_dir: str | Path,
    output_file: str | Path,
    quant: str = "q8_0",
    outtype: str = "bf16",
) -> Dict[str, Any]:
    """Export an HF directory to a real GGUF file via llama.cpp tools.

    ``q8_0``, ``f16``, ``bf16``, and ``f32`` are emitted directly by
    ``convert_hf_to_gguf.py`` in pure Python (no C++ build needed).
    Other quant types (e.g. ``q4_k_m``) first emit a ``bf16``/``f16`` GGUF
    and then run ``llama-quantize`` when available.
    """
    import sys

    hf_path = Path(hf_dir)
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter, quantizer = find_llama_cpp_tools()

    q_lower = quant.lower()
    direct_outtypes = {"q8_0", "f16", "bf16", "f32"}
    py_exe = sys.executable or "python"

    if q_lower in direct_outtypes:
        convert_cmd: List[str] = [
            py_exe,
            converter or "convert_hf_to_gguf.py",
            str(hf_path),
            "--outfile",
            str(out_path),
            "--outtype",
            q_lower,
        ]
        quant_cmd: Optional[List[str]] = None
    else:
        intermediate_path = out_path.with_name(out_path.stem + f".{outtype}.gguf")
        convert_cmd = [
            py_exe,
            converter or "convert_hf_to_gguf.py",
            str(hf_path),
            "--outfile",
            str(intermediate_path),
            "--outtype",
            outtype,
        ]
        quant_cmd = [quantizer or "llama-quantize", str(intermediate_path), str(out_path), quant.upper()]

    result: Dict[str, Any] = {
        "hf_dir": str(hf_path),
        "target_gguf": str(out_path),
        "quant": quant,
        "outtype": outtype,
        "converter_found": converter is not None,
        "quantizer_found": quantizer is not None,
        "executed": False,
        "commands": [convert_cmd] + ([quant_cmd] if quant_cmd else []),
    }

    if converter is not None:
        subprocess.check_call(convert_cmd)
        if quant_cmd is not None:
            if quantizer is not None:
                subprocess.check_call(quant_cmd)
                result["executed"] = True
            else:
                result["intermediate_gguf"] = str(out_path.with_name(out_path.stem + f".{outtype}.gguf"))
                result["executed"] = True
                script_path = out_path.with_suffix(".quantize_command.txt")
                script_path.write_text(" ".join(quant_cmd) + "\n", encoding="utf-8")
                result["commands_file"] = str(script_path)
        else:
            result["executed"] = True
    else:
        script_path = out_path.with_suffix(".export_commands.txt")
        lines = [" ".join(cmd) for cmd in result["commands"]]
        script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result["commands_file"] = str(script_path)

    return result
