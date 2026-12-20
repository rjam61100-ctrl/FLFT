# FLFT — Frozen-Local Fine-Tuning (凍結局所式追加学習)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-functionletere%2FFLFT-FFD21E.svg)](https://huggingface.co/functionletere/FLFT)

**FLFT (Frozen-Local Fine-Tuning)** は、大規模言語モデルの追加学習における逆伝播コストとメモリ負荷を削減し、さらにAttention等の内部モジュールを別アーキテクチャへ換装可能にするための軽量フレームワークです。

- **License**: MIT License
- **Version**: `0.4.0`
- **GitHub**: https://github.com/rjam61100-ctrl/FLFT
- **Hugging Face**: https://huggingface.co/functionletere/FLFT
- **Design Doc**: [docs/design_v0.4.md](docs/design_v0.4.md)
- **Benchmark Report (Qwen3.5-4B-Base on Radeon 8060S / ROCm 7.13)**: [docs/benchmark_report.md](docs/benchmark_report.md)

## 実測ハイライト（Qwen3.5-4B-Base / 日本語SFT）

| 条件 | Epoch 2 速度 | 合計時間 | Peak GPU VRAM | Eval PPL 変化 |
|---|---:|---:|---:|---:|
| Baseline (`LoRA_bf16`, 100件) | 319.5 tok/s | 155.33 s | 9,317.3 MB | +0.239 (悪化) |
| **FLFT V1** (100件, 常駐) | 5,933.5 tok/s (18.57x) | 23.29 s (6.67x) | 8,674.7 MB | **-0.067 (改善)** |
| **FLFT V1-LowVRAM** (100件, 推奨) | **5,536.4 tok/s** (E3: **7,835.2 tok/s / 24.5x**) | **21.57 s (7.20x)** | **1,768.1 MB (E2, -81.0%)** | — |
| **FLFT V1** (2000件, 本番想定) | **6,074.3 tok/s** | **472.67 s (約7.9分)** | **8,675.9 MB (+1.2MB)** | **-0.232 (改善)** |

詳細は [docs/benchmark_report.md](docs/benchmark_report.md) を参照してください。

## コア機構

1. **Epoch-Split Reuse（逆伝播レス構造）**
   - Epoch 1 でベースモデルの Forward のみを実行し、指定したブロック境界の中間表現（Hidden States）を `int8_per_token` / `fp8_e4m3fn` / `bf16` 等に量子化して `safetensors`（または `torch`）ストアに保存。
   - Epoch 2 以降はベースモデル本体の Forward/Backward をスキップし、キャッシュから読み出して学習対象モジュールのみを更新。
2. **Dynamic Local Freeze Router（決定論的ルールベース）**
   - VRAM 上限ガード、ステップ周期、損失の停滞回数、勾配ノルム閾値に加え、ヒステリシス＆クールダウンによる振動防止を搭載。
   - 上限付き LRU リングバッファ（`ActivationRingBuffer`）から直前表現を取得し、該当層のみをオンデマンドで局所更新。
3. **Config-Projected Swap（設定射影式アーキテクチャ換装）**
   - `AttentionSpec` と `CasterRegistry` により、同型コピー（GQA→GQA）、ヘッド圧縮（MHA→GQA）、異種変換（GQA/MHA → `LinearAttention` / `GatedSSMBlock`）をサポート。

## インストール

```bash
pip install -e ".[safetensors,dev]"
```

Hugging Face 連携機能を使う場合:

```bash
pip install -e ".[hf]"
```

## CLI クイックスタート（Python 1コマンドで起動）

> ※アーキテクチャ換装（Config-Projected Swap）は次期リリース対応として分離し、CLI は **V1 / V1-LowVRAM** による高速・省VRAM追加学習に特化しています。

**`pip install -e .` なしでも、リポジトリ直下の `run.py` を1つ実行するだけで起動できます。**

```bash
# 対話式ウィザード（青→白グラデーションロゴ起動・ドラッグ＆ドロップでパス入力可）
python run.py

# コマンド一発で高速・省VRAM学習 + リアルタイム監視 + エクスポート
python run.py train \
  --model /path/to/Qwen3.5-4B-Base \
  --dataset /path/to/train.jsonl \
  --max-samples 100 \
  --epochs 2 \
  --max-seq-len 256 \
  --lr 5e-4 \
  --low-vram \
  --export hf \
  --output-dir outputs/qwen35_flft

# GGUF ファイルのメタデータ確認 / ベースモデル連携
python run.py inspect-gguf path/to/model.gguf
python run.py train --model path/to/model.gguf --gguf-base /path/to/base_model --dataset /path/to/data.jsonl --low-vram

# 保存済みアダプタの HF / GGUF エクスポート
python run.py export --adapter-dir outputs/qwen35_flft --format gguf --quant q8_0 --output-dir outputs/gguf_out
```

Windows で `.venv-rocm` を使う場合:

```powershell
.venv-rocm\Scripts\python.exe run.py
```

`pip install -e ".[safetensors,dev]"` を入れた環境では `flft` コマンドでもそのまま起動できます。

## チューニングガイド（ハイパーパラメータ調整）

| オプション | 推奨目安 | 調整のポイント |
|---|---|---|
| `--low-vram` | **ON 推奨**（省VRAM時） | E1 キャプチャ後にベースモデルを解放し、E2 以降の GPU VRAM を **1.4〜1.8 GB 台（4B時）** まで削減します。 |
| `--lr` | `2e-4` 〜 `5e-4` | 少量データ（100件前後）や Loss が揺れる場合は `1e-4`〜`2e-4` に下げる。収束が遅い場合は `5e-4`〜`1e-3`。 |
| `--epochs` | `2` 〜 `5` | E2 以降は超高速（`~5,500–7,800 tok/s`）なので増やしても低コスト。ただし Eval Loss / PPL が悪化し始めたら止める。 |
| `--adapter-rank` | `32` / `64` / `128` | 表現力を上げたい場合は `128`、少量データで過学習を抑えたい場合は `16`〜`32`。 |
| `--max-seq-len` | `256` / `512` / `1024` | 長くすると文脈保持は良くなりますが、E1 のキャッシュ容量が線形に増えます（`int8_per_token`, `256` で約 `0.63 MB/件`）。 |
| `--cache-quant` | `int8_per_token` | 容量と精度のベストバランス。精度最優先なら `bf16`、さらなる省容量が必要なら `fp8_e4m3fn`（非対応環境では自動フォールバック）。 |
| `--batch-size` | `1` 〜 `4` | VRAM に余裕がある環境で `2`〜`4` に上げると E2 以降のスループットがさらに伸びます。 |

**困ったときの処方箋**
- **過学習する（Train Loss だけ下がって出力が不自然）**: `--lr` を半分にし、`--epochs 2`・`--adapter-rank 32` にする。
- **GPU VRAM が足りない**: `--low-vram` を付け、`--batch-size 1`・`--max-seq-len 256`・`--cache-quant int8_per_token` にする。
- **キャッシュ容量を節約したい**: `--max-samples` を絞るか `--cache-quant int8_per_token` を使う。

## クイックテスト & ベンチマーク

```bash
pytest
python examples/benchmark_demo.py
```

## ディレクトリ構成

```text
FLFT/
├── docs/design_v0.4.md
├── src/flft/
│   ├── config.py
│   ├── cache/          # quant.py, store.py, buffer.py
│   ├── router/         # policy.py
│   ├── swap/           # spec.py, modules.py, caster.py
│   ├── engine/         # capture.py, trainer.py
│   └── hf.py           # Hugging Face transformers / Hub 連携
├── examples/benchmark_demo.py
└── tests/
```
