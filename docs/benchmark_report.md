# FLFT 実証ベンチマークレポート（V1 / V2）

- **対象モデル**: `Qwen/Qwen3.5-4B-Base`（32層ハイブリッド：`linear_attention` × 3 + `full_attention` × 1、`bfloat16`、約4.2B params）
- **実行環境**: Windows 11 / **AMD RYZEN AI MAX+ 388 / Radeon(TM) 8060S Graphics**（`gfx1151`, ユニファイドメモリ 32.87 GB 認識）
- **スタック**: Python 3.12 / PyTorch `2.12.0a0+rocm7.13.0a20260313` / HIP `7.2.0` / `transformers 5.27.1` / `peft 0.22.0`
- **データセット**: `OysterCoreAI/SFT-General-Japanese-60K`（同一シード `42`・同一プロンプト形式・`max_seq_len=256`・`batch_size=1`）
- **生データ**:
  - [experiments/results_100.json](../experiments/results_100.json)
  - [experiments/results_2000_flft.json](../experiments/results_2000_flft.json)
  - [experiments/results_v2c.json](../experiments/results_v2c.json)

> ※ Windows ROCm 環境では `bitsandbytes` 4-bit CUDA 拡張が未提供のため、ベースラインは同一 `bfloat16` の LoRA (`r=16, alpha=32`) で計測しています。

---

## 1. 総合比較表（100件 × 2エポック 公平比較）

| 手法 | 学習パラメータ | E1 時間 | **E2 時間 (tok/s)** | **E2 高速化比** | 合計時間 | Peak GPU Alloc | Eval PPL (Before→After) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`LoRA_bf16`) | 21.2M (0.50%) | 78.48 s | 76.84 s (319.5) | 1.00x | 155.33 s | 9,317.3 MB | 3.557 → 3.796 (+0.239) |
| **FLFT V1** (常駐) | 332.8K (0.008%) | 19.12 s | 4.14 s (5,933.5) | 18.57x | 23.29 s | 8,674.7 MB | 3.557 → **3.490 (-0.067)** |
| **FLFT V1-LowVRAM** (推奨) | 332.8K (0.008%) | **17.14 s** | **4.43 s (5,536.4)** / E3: **3.13 s (7,835.2)** | **17.3x (E2) / 24.5x (E3)** | **21.57 s (7.20x)** | **1,768.1 MB (E2, -81.0%)** | — |
| FLFT V2-A (E2 Unload 初期版) | 332.8K (0.008%) | 24.49 s | 7.75 s (3,170.0) | 9.91x | 32.24 s | 3,955.7 MB (E2) | — |
| FLFT V2-B (Last-2 解凍) | 220.4M (5.24%) | 30.29 s | 12.64 s (1,941.7) | 6.08x | 42.93 s | 9,989.0 MB | 3.557 → 4.299 (+0.742) |

### 主な知見
1. **Epoch 2 / 3 スループット & 極限省VRAM（V1-LowVRAM）**: 二重コピーと E1 の不要な逆伝播を排し、E1 完了後に 32層バックボーンを解放することで、**E2 GPU Peak Alloc `1,768.1 MB`（LoRA比 -81.0%、E1比 -78.5%）** を達成しながら **合計 `21.57 s`（7.20倍速）**、定常再利用（E3）では **`7,835.2 tok/s`（24.5倍速）** に到達しました。
2. **表現力と過学習のトレードオフ（V2-B）**: 末尾 2 ブロックをフル解凍（220M params）しても Epoch 2 は **6.08倍高速**（Loss `1.476 → 0.795`）。ただし 100件データでは容量が大きすぎて過学習（`PPL +0.742`）したため、少量データでは V1 残差アダプタ（または LoRA on Last-K）が有効です。

---

## 2. 本番想定スケール（2000件 × 2エポック）

| 指標 | FLFT V1 (2000件 / eval=50) |
|---|---:|
| Epoch 1 (capture + train) | **392.47 s** (1,235.2 tok/s) |
| **Epoch 2 (pure reuse)** | **79.81 s** (**6,074.3 tok/s**) |
| **合計時間** | **472.67 s（約 7分53秒）** |
| Train Loss (E1 → E2) | 1.2898 → 1.2505 |
| **Eval PPL (Before → After)** | 3.742 → **3.510 (-0.232 改善)** |
| **Peak GPU Alloc** | **8,675.9 MB**（100件比 **+1.2 MB**） |
| Peak / Avg System RAM | 11.55 / 11.27 GB |
| **Peak / Avg GPU 使用率** | **82.7% / 75.6%** |
| Cache Size (`int8_per_token`) | **1,260.0 MB (約 1.23 GB)** |
| 推論速度（64 tok生成） | **11.96 tok/s** |

> `LoRA_bf16` の 2000件換算見込み（100件実測ベース）は約 51分。FLFT V1 は **約 7分53秒** で完走し、データ量が 20 倍になっても GPU VRAM 増加はわずか **+1.2 MB** でした。

---

## 3. V2-C: Config-Projected Swap + 局所蒸留（Layer 31）

`Qwen3.5-4B-Base` の `full_attention`（layer 31: `H=2560, heads=16, kv=4, D=256, attn_output_gate=True`）から `AttentionSpec` を自動抽出し、`LinearAttention` へ型整形換装。ベースモデルをアンロードした状態で 40バッチ × 3パスの局所蒸留を実行しました。

- **所要時間**: **10.80 s**（上流・下流の逆伝播なし）
- **Distill Loss (MSE + 0.5×Cosine)**: `132.91 → 73.84 → 64.18`（**-51.7%**）
- **Cosine Similarity**: `0.0156 → 0.0135 → 0.0171`
- **今後の改善ポイント**: `Qwen3.5` の `full_attention` は **`attn_output_gate` + `qk_norm` + `mRoPE`** を備えるため、V3 では `LinearAttention` アダプタ側にもこれらを組み込み、より長期の蒸留（数百〜数千バッチ）で方向類似度（Cosine Sim）を引き上げる予定です。

---

## 4. 今後の検証課題（公開後のロードマップ）
1. CUDA 環境での `bitsandbytes` **4-bit NF4 QLoRA** との直接比較（2000件・長文コンテキスト `2048`〜`4096`）
2. `V2-B`（Last-K）に LoRA を適用し、過学習を抑えながら表現力を引き上げる実験
3. `V2-C` の `GatedLinearAttention`（`output_gate` + `qk_norm`）対応と多層置換検証
