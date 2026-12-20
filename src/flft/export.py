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


def resolve_base_model(
    model_spec: str,
    gguf_base_override: Optional[str] = None,
) -> tuple[str, Optional[GGUFInfo]]:
    """Resolve local directory, GGUF path, cached snapshot, or HF model ID.

    Strips surrounding quotes (useful for drag-and-drop paths on Windows).
    When ``model_spec`` points to a ``.gguf`` file, inspects its metadata and
    resolves the companion Hugging Face base model for FLFT training.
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

    if p.exists() and p.is_dir():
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


def export_hf_package(
    base_model_path: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Export a self-contained FLFT HF package (config + tokenizer refs + adapter weights)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ad = Path(adapter_dir)

    for fname in ("adapter.safetensors", "adapter.pt", "flft_adapter_config.json"):
        src = ad / fname
        if src.exists():
            shutil.copy2(src, out / fname)

    base = Path(base_model_path)
    if base.exists() and base.is_dir():
        for fname in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "generation_config.json",
        ):
            src = base / fname
            if src.exists():
                shutil.copy2(src, out / fname)

    manifest = {
        "format": "flft-hf-adapter-package",
        "base_model": str(base_model_path),
        "adapter_dir": str(ad),
        "note": "Attach FLFTResidualAdapter as a pre-hook on final_norm during inference.",
    }
    (out / "flft_export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out


def find_llama_cpp_tools() -> tuple[Optional[str], Optional[str]]:
    """Locate convert_hf_to_gguf.py and llama-quantize if installed on PATH."""
    converter = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf")
    quantizer = shutil.which("llama-quantize") or shutil.which("quantize")
    return converter, quantizer


def export_gguf(
    hf_dir: str | Path,
    output_file: str | Path,
    quant: str = "q8_0",
    outtype: str = "bf16",
) -> Dict[str, Any]:
    """Export an HF directory to GGUF via llama.cpp tools when available.

    If ``llama.cpp`` tools are not installed, writes a ready-to-run export script
    manifest and returns clear next-step instructions instead of failing abruptly.
    """
    hf_path = Path(hf_dir)
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter, quantizer = find_llama_cpp_tools()

    f16_path = out_path.with_name(out_path.stem + f".{outtype}.gguf")
    convert_cmd: List[str] = [
        "python",
        converter or "convert_hf_to_gguf.py",
        str(hf_path),
        "--outfile",
        str(f16_path),
        "--outtype",
        outtype,
    ]
    quant_cmd: Optional[List[str]] = None
    if quant.lower() not in ("f16", "bf16", "f32"):
        quant_cmd = [quantizer or "llama-quantize", str(f16_path), str(out_path), quant.upper()]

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
        if quant_cmd is not None and quantizer is not None:
            subprocess.check_call(quant_cmd)
        result["executed"] = True
    else:
        script_path = out_path.with_suffix(".export_commands.txt")
        lines = [" ".join(cmd) for cmd in result["commands"]]
        script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result["commands_file"] = str(script_path)

    return result
