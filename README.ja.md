# Anima Metal

**Apple Silicon向けのAnima推論エンジン。Rustと独自Metalカーネルで動作します。**

[English](README.md) · [使い方](#使い方) · [ベンチマーク](benchmarks/README.md) · [4K研究](docs/research-4k.md)

<p align="center">
  <a href="examples/garden.png"><img src="examples/garden.png" width="48%" alt="月夜の庭園"></a>
  <a href="examples/fullbody-native.png"><img src="examples/fullbody-native.png" width="48%" alt="温室の全身イラスト"></a>
</p>

<p align="center">
  <a href="examples/astronomer.png"><img src="examples/astronomer.png" width="48%" alt="天文学者、2048×2048"></a>
  <a href="examples/botanical.png"><img src="examples/botanical.png" width="48%" alt="植物の錬金術師、2048×2048"></a>
</p>

<p align="center"><b>天文学者 · 2048 × 2048 · ピーク物理メモリ3.94 GiB</b><br>Turbo v1.2、8step、M1 Max · <a href="benchmarks/astronomer-2k.json">実測データ</a></p>

## 性能

![2K画像復元のメモリ削減](assets/memory.svg)

![同一画像を生成する従来方式と最適化方式の時間比較](assets/time.svg)

[実測データと測定条件](benchmarks/README.md)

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

## 4K研究

<a href="docs/research-4k.md"><img src="examples/4k-research.jpg" width="55%" alt="段階生成による2304×4096の研究画像"></a>

2304×4096の段階生成は83.76秒、5.10 GiBで完走しました。固定解像度の直接4K生成では人体や細部の安定化が課題です。[研究結果](docs/research-4k.md)。

## 出典

[出典・モデルライセンス](NOTICES.md)。モデル重みは別途取得してください。
