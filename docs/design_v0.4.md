# 凍結局所式追加学習（Frozen-Local Fine-Tuning: FLFT）設計書 v0.4

- **ステータス**: 実装フェーズ（v0.3 からの改善反映済み）
- **想定ライセンス**: MIT License
- **実装言語**: Python（PyTorch 2.x）

---

## 1. v0.3 → v0.4 の主な改善点

v0.3 の基本コンセプトを維持しつつ、実装・収束・メモリ管理の観点で以下を明確化・強化しました。

1. **勾配経路とキャッシュ陳腐化（Staleness）の明確化**
   - 凍結された下流層をスキップしつつ任意層を更新するには、**逆伝播の出口**が必須です。
   - v0.4 では学習モードを以下の 3 種類に整理して組み合わせます：
     - **Reuse-Only（完全逆伝播レス）**: キャッシュした層境界の Hidden States を学習対象ヘッド／サイドモジュール／換装済み末尾ブロックへ流し、ベースモデルの Forward/Backward を完全に省略。
     - **Local Distillation（局所整合更新）**: 解凍・換装された中間層 $l$ に対し、直前キャッシュ $h_{l-1}$ を入力、直後キャッシュ $h_l$ を教師信号として局所 Loss（MSE / Cosine）を計算。下流層を一切動かさずに任意の異種モジュールを学習可能。
     - **Suffix Active Window（連続窓更新）**: タスク Loss で上流層を更新する必要がある場合のみ、指定層から終端までの窓を一時的に解凍し、内蔵リングバッファの表現から局所再計算。
2. **量子化 Codec のプラガブル化**
   - `fp32` / `fp16` / `bf16` / `int8_per_token`（per-token absmax 量子化） / `fp8_e4m3fn`（対応環境向け）を統一インターフェースで切替可能に。
   - Hidden States に加えて `labels` / `attention_mask` / `position_ids` などのメタ情報もセットで永続化。
3. **Rule-Based Router の振動防止とメモリガード**
   - `max_vram_ratio`（VRAM上限ガード）、`unfreeze_every_n`（周期）、`stall_patience`（損失停滞）、`grad_norm_threshold`（勾配ノルム閾値）に加え、**最小解凍維持ステップ（クールダウン／ヒステリシス）** を導入。
   - 解凍・オンデマンドロードが毎ステップ振動するのを防止。
4. **Activation Ring Buffer（容量上限付き）**
   - 保持層数（`max_layers`）と最大バイト数（`max_bytes`）の両方で LRU Eviction を行うリングバッファを実装。
5. **Config-Projected Swap のレジストリ化**
   - 共通の中間仕様 `AttentionSpec` を定義し、`CasterRegistry` を通じて同型コピー・ヘッド圧縮（MHA→GQA）・異種変換（MHA/GQA → LinearAttention / GatedSSM）を宣言的に登録・実行可能に。

---

## 2. アーキテクチャ概要

```text
[Epoch 1: Capture]
Input Batch ─▶ Base Model (torch.inference_mode, Forward only)
                  ├─▶ Block Boundary Hidden States (layer k)
                  └─▶ QuantCodec (int8_per_token / fp8 / bf16) ─▶ CacheStore (mmap / safetensors)

[Epoch 2+: Frozen-Local Reuse]
CacheStore ─▶ DynamicLocalFreezeRouter (Rule-based Policy)
                  ├─ FREEZE          : キャッシュ表現をそのまま再利用 (Backwardなし)
                  ├─ UNFREEZE_DISTILL: 直前/直後キャッシュを使い局所蒸留で更新
                  └─ UNFREEZE_LOCAL  : 該当層をオンデマンド取得し局所Forward/Backward
```

---

## 3. モジュール構成

| パス | 役割 |
|---|---|
| `src/flft/config.py` | 全体設定 dataclass 群 |
| `src/flft/cache/quant.py` | 低精度量子化 / 逆量子化 Codec |
| `src/flft/cache/store.py` | Epoch-Split キャッシュストア（mmap / safetensors） |
| `src/flft/cache/buffer.py` | 上限付き LRU リングバッファ |
| `src/flft/router/policy.py` | 決定論的ルールベース動的凍結ルーター |
| `src/flft/swap/spec.py` | `AttentionSpec`（型整形の共通スキーマ） |
| `src/flft/swap/modules.py` | 標準 GQA・Linear Attention・Gated SSM 互換ブロック |
| `src/flft/swap/caster.py` | 型整形インターフェース `ModuleCaster` / `CasterRegistry` |
| `src/flft/engine/capture.py` | Epoch 1 キャプチャエンジン |
| `src/flft/engine/trainer.py` | FLFT トレーナー（Reuse / 局所蒸留 / 動的解凍） |
| `src/flft/hf.py` | Hugging Face `transformers` / Hub 連携ユーティリティ |
