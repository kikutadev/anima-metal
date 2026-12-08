# Benchmarks

## Stock MFlux / MLX

![Generation time and peak memory](../assets/stock-quant.svg)

| Resolution | Anima Metal / MLX precision | Time (Metal / MLX) | Peak memory (Metal / MLX) |
|---|---|---:|---:|
| 1024×1280 | Dense / BF16 | 41.96 / 52.27 s | 3.67 / 24.00 GiB |
| 1024×1280 | MLP INT8 / Q8 | 46.24 / 66.00 s | 2.83 / 24.02 GiB |
| 1024×1280 | Selective MLP INT4 / Q4 | 52.55 / 62.42 s | 2.47 / 23.92 GiB |
| 2048×2048 | Dense / BF16 | 213.23 / 222.88 s | 3.94 / 31.91 GiB |

M1 Max (32 GB), Anima Turbo v1.1, 8 steps, guidance 1, seed 42117. MFlux 0.24.0 / MLX 0.32.4 uses the standard CLI and default compute/memory settings, with the documented quantization flag only for Q8/Q4. Anima Metal uses the Exact preset. Its 2K run uses block-chunk=1 and mlp-rows=4096.

Time includes model loading through PNG saving. Memory is the macOS peak physical footprint of the MLX process or the largest sequential native phase, not whole-system peak. Each row is one run per backend; the 2K pair is from an earlier engine revision. Cache and host load were not isolated. Native quantization covers only MLP weights (four blocks retain INT8 in INT4 mode); MLX quantizes eligible layers at load time. Compute precision and random streams differ.

[1024×1280 raw report](stock-native-v11.json) · [2K raw report](stock-mlx-2k-v11.json) · [Earlier runs and research](research.md)

## Generated images

| | Dense | 8-bit | 4-bit |
|---|---|---|---|
| Anima Metal | ![Dense](../examples/stock-rust.png) | ![INT8](../examples/stock-q8-rust.png) | ![INT4](../examples/stock-q4-rust.png) |
| MFlux / MLX | ![BF16](../examples/stock-mlx.png) | ![Q8](../examples/stock-q8-mlx.png) | ![Q4](../examples/stock-q4-mlx.png) |

All six 1024×1280 outputs reproduce the pixels of their respective earlier runs. [2K Anima Metal image](../examples/stock-2k-rust.png) · [2K MLX image](../examples/stock-2k-mlx.png).

## Reproduce

Install MFlux 0.24.0 and MLX 0.32.4. Use an idle Apple Silicon Mac and a local upstream Anima snapshot containing Turbo v1.1, Qwen and VAE. See [tokenizer setup](../docs/usage.md#quick-start). Create the output parent directory first.

```sh
python scripts/benchmark-stock-mlx.py target/release/anima-metal \
  ANIMA_SNAPSHOT QWEN_TOKENIZER T5_TOKENIZER examples/prompt.txt output/stock-comparison \
  --width 1024 --height 1280 --repeats 2
```

Use `--mlx-quantize 8 --rust-mlp-bits 8` (or 4 for both) for quantized configurations, or `--width 2048 --height 2048` for 2K. The runner alternates engine order. Equal bit labels do not imply equal quantization coverage or quality.
