# Anima Metal

**Memory-efficient Anima inference for Apple Silicon.**

[日本語](README.ja.md) · [Quick start](#quick-start) · [Benchmarks](benchmarks/README.md)

<p align="center">
  <a href="examples/garden.png"><img src="examples/garden.png" width="48%" alt="Moonlit garden portrait"></a>
  <a href="examples/fullbody-native.png"><img src="examples/fullbody-native.png" width="48%" alt="Full-body character in a conservatory"></a>
</p>

<p align="center">
  <a href="examples/astronomer.png"><img src="examples/astronomer.png" width="48%" alt="Astronomer, 2048 × 2048"></a>
  <a href="examples/botanical.png"><img src="examples/botanical.png" width="48%" alt="Botanical alchemist, 2048 × 2048"></a>
</p>

## Performance

![Generation time and peak memory vs stock MFlux / MLX](assets/stock-quant.png)

[Measurement conditions, 2K results and generated images](benchmarks/README.md)

## Native inference

- Qwen3 text encoder → Anima DiT → Qwen VAE → PNG, entirely in Rust and Metal.
- Original BF16 checkpoints, fused GEMM/attention, phase-scoped memory and sequential seed reuse.
- Euler and ER-SDE, multiple load-time LoRAs, standard classifier-free guidance (CFG) for non-distilled models, and optional MLP quantization / negative attention guidance.

## Quick start

Apple Silicon Mac with Rust and Xcode Command Line Tools.

```sh
git clone https://github.com/kikutadev/anima-metal.git
cd anima-metal
cargo build --release --locked
```

[Download the required model files and tokenizers](docs/usage.md#quick-start), then generate:

```sh
target/release/anima-metal generate \
  qwen_3_06b_base.safetensors anima-turbo-v1.2.safetensors \
  qwen_image_vae.safetensors qwen-tokenizer.json t5-tokenizer.json \
  examples/prompt.txt 1024 1280 8 42117 output.png --preset=exact
```

[CLI options and batch generation](docs/usage.md) · [Roadmap](docs/ROADMAP.md)

## Attribution

[MIT License](LICENSE) · [Notices and model terms](NOTICES.md). Model weights are obtained separately.
