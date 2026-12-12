# Anima Metal

Apple Silicon向けのAnima Base / Turbo独立推論エンジン。RustとMetalで、文章入力からPNG保存まで実行します。MLX・MPS・Python・Swiftは推論時に不要です。


## 使い方

Apple Silicon Mac、Xcode Command Line Tools、Rust/Cargoを用意し、`cargo build --release --locked` を実行します。検証済み実機はM1 Max 32GBです。モデル重みとトークナイザーは[英語READMEの取得表](usage.md#quick-start)から別途取得してください。T5のモデル重みは不要です。T5 tokenizer.jsonの初回変換のみ任意のPythonスクリプトを利用できます。

```sh
target/release/anima-metal generate \
  qwen_3_06b_base.safetensors anima-turbo-v1.2.safetensors \
  qwen_image_vae.safetensors qwen-tokenizer.json t5-tokenizer.json \
  examples/prompt.txt 1024 1280 8 42117 output.png
```

生成画像とJSON計測結果が保存されます。各工程は別プロセスで順次実行し、GPUメモリを工程間で解放します。

## 連続生成

同じモデル・プロンプト・解像度のままseedだけを変える場合は、上記の generate を generate-batch に変え、seedを `42117,42118` のようにカンマで区切り、最後に新規出力ディレクトリを指定します。1〜32個の重複しないseedに対応。文章条件とDiT重みを1回だけ読み込み、GPU作業領域を使い回して一枚ずつノイズ除去します。DiT終了後、VAEを一枚ずつ実行します。seed名のPNGと report.json を保存します。異なる文章・解像度は別の呼び出しが必要です。

## 統合設定

`--preset=exact` で融合演算、Attentionの直接配置と64-queryタイル、大きなMLPタイル、GPU命令エンコーダー再利用、VAEの最適化をまとめて選択します。AttentionのFP32集約を維持し、`--mlp-bits=8` または `--mlp-bits=4` とも併用できます。重みの量子化自体は近似です。実験設定であり標準ではありません。JSONでGPU実行区間、CPU命令準備時間、全工程時間を区別します。

## ネガティブ条件制御（実験）

`--negative-prompt=FILE --nag-scale=3 --nag-steps=4` でNAGを有効にします。負の文章K/Vを事前計算し、正のqueryを共有するためDiT全体の2重実行は不要です。生成画像は意図的に変化します。tauとalphaも調整可能です。

## 4ステップLoRA（実験）

Base v1.0と[4step v3 LoRA](https://huggingface.co/sorryhyun/anima-turbo-4step/tree/67a5ce82b01cd84a3913d3e6b6ded6c62e4c61a3)を別途取得。generateで4ステップを指定し、`--preset=exact --sampler=er_sde --lora=FILE --lora-scale=1` を追加。対象364行列をロード時にGPU上で合成し、生成中の追加行列演算をなくします。未知の形式は拒否。通常のdown/up/alphaのみ対応します。2KはTurbo v1.2・8ステップ・`--preset=exact --block-chunk=1 --mlp-rows=4096` で実測済み。

## GPU命令分割（実験）

`--vae-queries=32 --vae-query-chunk=4096` は全画像の参照情報を維持したVAE分割。 `--preset=exact --attention-head-chunk=4` はDiTのheadを別GPU命令に分割します。任意設定、速度優位は未確定。generateの `--keep-latent` はVAE前にOUTPUT.f32を残すため、復元のみの再試行が可能。

## 通常CFG・複数LoRA

非蒸留Baseでは `--preset=exact --mlp-bits=16 --sampler=er_sde --cfg=4.5 --negative-prompt=negative.txt` を使います。CFG>1では正負のDiT推論を行い、正負のK/Vを個別に保存し、FP32で速度を合成してサンプラーを更新します。NAGとは別方式です。固定解像度・dense・KVキャッシュの条件に対応。

`--lora=style.safetensors --lora-scale=0.8 --lora=detail.safetensors --lora-scale=0.35` のように複数指定できます。強度省略時は1。通常のDiTブロックdown/up/alpha形式（FP16/BF16/FP32）のみ。重複する対象はFP32で合成しBF16へ丸めます。合成済みチェックポイントは保存せず、対象と強度をJSONに記録します。テキストエンコーダLoRA、LoKr、LoHaは未対応です。

## 性能設定

標準は非量子化・文章K/V再利用。オプションは `--mlp-bits=8`（省メモリ、近似）、`--mlp-bits=4`（選択的4bit、省メモリ実験・速度低下と画質差あり）、`--mlp-rows=1024`（作業領域の分割）、`--fused-gelu`（同じ丸めの融合演算）、`--half-pv`（Attentionの一部をFP16化、近似）、`--block-chunk=2`（GPU命令の分割）。詳細は `--help`。

追加の実験設定は `--fused-residual`（残差融合）、`--direct-attention`（直接配置）、`--fast-vae`（VAEの128bitロード・残差融合）、`--shape-quant`（形状別低bitロード）。対応する従来PNGとの一致を確認したが速度は形状・負荷に依存するため任意設定。

## 実行前の生成計画

```sh
target/release/anima-metal plan 1024 1280 8 --preset=exact
```

モデルやGPUを使わず、DiTの各ステップの解像度・トークン数・ノイズ量・疎Attention予算をJSONで確認できます。DiTのカーネル設定の組合せも事前検証します。モデルファイル・VAE固有の制約・実機GPUは生成時に検証します。画質は予測しません。

`inspect-latent INPUT.f32 WIDTH HEIGHT` は保存した潜在データのRMSと横・縦方向の隣接構造をモデル・GPUなしで計測します。生成時も各ステップで同じ構造指標を記録します。画質の採点ではなく、構造崩壊の診断用です。

## ソース構成と検証

`gpu.rs` はMetalの実行制御、`model.rs` はDiTの重み、`workspace.rs` はブロック実行と作業領域、`config.rs` は型付き生成設定と解像度計画、`backend_config.rs` はカーネル設定、`denoise.rs` は生成ループ、`denoise_step.rs` は1ステップのDiT演算とサンプラー更新、`geometry.rs` は位置・ノイズ、`pipeline.rs` は生成全体の制御を担当します。`text.rs` と `vae.rs` は文章条件・画像復元、`benchmarks.rs` と `tests.rs` は計測・検証です。

```sh
cargo test --release --locked
```

[実測結果](../benchmarks/README.md)。参照画像制御は未実装です。RGB仕上げ処理 `finish` は独立した後処理です。

[出典とライセンス](../NOTICES.md)。モデル重みは同梱しません。ソースコードは[MITライセンス](../LICENSE)で公開します。

## ComfyUI（実験的）

[導入手順とワークフロー](usage.md#comfyui)。独自生成ノードと連結可能なLoRAノードを提供します。標準IMAGEとWan21形式LATENT（16チャンネル、時間軸1）の両方を出力し、標準VAEDecodeに接続できます。Anima Metal Model を標準KSamplerに接続できます。CLIPLoader/CLIPTextEncode、LoraLoaderModelOnly、VAEDecodeも実生成で検証しました。標準CLIPを使用する場合、追加のtokenizerファイルは不要です。実験的な [Anima Metal VAE Loader](../comfyui_anima_metal/workflows/ksampler-native-vae.json) は標準VAEDecodeに接続し、PNGを経由せずネイティブMetalからRGB float32を返します。デコード専用で、実モデルでバッチと単体のRGB完全一致、標準サンプラーとLoRAの実グラフを確認済みです。対応サンプラーは検証済みのEulerとER-SDE、スケジューラはsimpleです。 [Turbo 4step v3用ワークフロー](../comfyui_anima_metal/workflows/ksampler-turbo-lora.json) は標準LoraLoaderModelOnlyとNative VAEを使用し、強度1・ER-SDE・4ステップ・CFG 1を設定済みです。AnimaのLLMアダプター内の線形重みも適用対象に追加しました。別体のQwen重みは対象外です。
