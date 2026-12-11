# Anima Metal

**Apple Silicon向けの省メモリなAnima推論エンジンです。**

[English](README.md) · [使い方](#使い方) · [ベンチマーク](benchmarks/README.md)

## ComfyUI（実験的）

[導入手順・ワークフロー](docs/usage.md#comfyui) — 標準KSampler・CLIPTextEncode・LoraLoaderModelOnly・VAEDecode、および独立したネイティブ生成ノード。

## 性能

![標準MFlux / MLXとの生成時間・ピークメモリ比較](assets/stock-quant.png)

[計測条件・2Kの結果](benchmarks/README.md)

## 主な機能

- Qwen3、Anima DiT、Qwen VAEをRustとMetalで実装しています。
- 元のBF16重みを読み込み、融合演算、工程ごとのメモリ解放、連続生成での重み再利用に対応します。
- Euler、ER-SDE、複数LoRAのロード時合成、非蒸留モデル向け通常CFG、オプションのMLP量子化とネガティブ条件のAttention制御に対応します。

## 使い方

Apple Silicon Mac、Rust、Xcode Command Line Toolsが必要です。

```sh
git clone https://github.com/kikutadev/anima-metal.git
cd anima-metal
cargo build --release --locked
```

[モデルとトークナイザーの入手方法](docs/usage.ja.md)を参照し、画像を生成してください。

```sh
target/release/anima-metal generate \
  qwen_3_06b_base.safetensors anima-turbo-v1.2.safetensors \
  qwen_image_vae.safetensors qwen-tokenizer.json t5-tokenizer.json \
  examples/prompt.txt 1024 1280 8 42117 output.png --preset=exact
```

[CLIオプションと連続生成](docs/usage.ja.md) · [ロードマップ](docs/ROADMAP.md)

## 出典

[MITライセンス](LICENSE) · [出典・モデルライセンス](NOTICES.md)。モデル重みは別途取得してください。
