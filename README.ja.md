# Anima Metal

**Apple Silicon向けの省メモリなAnima推論エンジンです。**

[English](README.md) · [使い方](#使い方) · [ベンチマーク](benchmarks/README.md)

<p align="center">
  <a href="examples/garden.png"><img src="examples/garden.png" width="48%" alt="月夜の庭園"></a>
  <a href="examples/fullbody-native.png"><img src="examples/fullbody-native.png" width="48%" alt="温室の全身イラスト"></a>
</p>

<p align="center">
  <a href="examples/astronomer.png"><img src="examples/astronomer.png" width="48%" alt="天文学者、2048×2048"></a>
  <a href="examples/botanical.png"><img src="examples/botanical.png" width="48%" alt="植物の錬金術師、2048×2048"></a>
</p>

## 性能

![Anima Metalと標準MFlux / MLXのメモリ・生成時間比較](assets/stock-mlx.svg)

[標準CLIの計測条件](benchmarks/README.md#stock-mflux--mlx)

![共通入力・MLP精度でのDiT比較](assets/controlled-precision.svg)

[DiT比較の計測条件と生成画像](benchmarks/README.md#controlled-dit-comparison)

## 主な機能

- Qwen3、Anima DiT、Qwen VAEをRustとMetalで実装しています。
- 元のBF16重みを読み込み、融合演算、工程ごとのメモリ解放、連続生成での重み再利用に対応します。
- Euler、ER-SDE、LoRA、MLP量子化、ネガティブ条件のAttention制御に対応します。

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

[出典・モデルライセンス](NOTICES.md)。モデル重みは別途取得してください。
