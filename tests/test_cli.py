"""Tests for FLFT CLI helpers: gradient logo, data loader, GGUF reader, and export."""

import json
import struct
from pathlib import Path

import torch

from flft.cli import build_parser
from flft.cli_ui import print_flft_gradient
from flft.data import load_raw_pairs
from flft.export import export_gguf, export_hf_package, inspect_gguf, save_flft_adapter


def test_gradient_banner_prints(capsys) -> None:
    print_flft_gradient()
    out = capsys.readouterr().out
    assert "███" in out
    assert "Frozen-Local Fine-Tuning" in out


def test_data_loader_supports_multiple_schemas(tmp_path: Path) -> None:
    p = tmp_path / "data.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "こんにちは"}, {"role": "assistant", "content": "こんにちは！"}]},
        {"instruction": "要約して", "input": "長い文章", "output": "短い文章"},
        {"text": "プレーンテキストサンプル"},
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    pairs = load_raw_pairs(str(p))
    assert len(pairs) == 3
    assert "こんにちは" in pairs[0][0]
    assert pairs[1][1] == "短い文章"
    assert pairs[2][0] == ""


def test_inspect_gguf_header_fallback(tmp_path: Path) -> None:
    gpath = tmp_path / "dummy.gguf"
    # Minimal GGUF v3 header: magic + version(3) + tensor_count(2) + kv_count(0)
    gpath.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 2, 0))
    info = inspect_gguf(gpath)
    assert info.version == 3
    assert info.tensor_count == 2
    assert info.kv_count == 0


def test_adapter_save_and_export_commands(tmp_path: Path) -> None:
    adapter = torch.nn.Linear(8, 8)
    ad_dir = tmp_path / "adapter"
    save_flft_adapter(adapter, ad_dir, {"base_model": "dummy/model", "adapter_rank": 8})
    assert (ad_dir / "flft_adapter_config.json").exists()

    hf_dir = tmp_path / "hf_out"
    export_hf_package(str(tmp_path), ad_dir, hf_dir)
    assert (hf_dir / "flft_export_manifest.json").exists()

    res = export_gguf(hf_dir, tmp_path / "model.gguf", quant="q8_0")
    assert "commands" in res
    assert res["target_gguf"].endswith("model.gguf")


def test_cli_parser_subcommands() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["train", "--model", "Qwen/Qwen3.5-4B-Base", "--dataset", "data.jsonl", "--epochs", "2", "--low-vram"]
    )
    assert args.command == "train"
    assert args.low_vram is True
    assert args.epochs == 2
