# Benchmarks

Apple M1 Max, 32 GB. Generation time includes text, DiT, VAE and PNG saving; DiT and decoder comparisons are labeled separately. Memory uses the macOS lifetime peak physical footprint of each process; the full pipeline reports the largest phase. Historical timings were not load-controlled.

## Stock MFlux / MLX

![Anima Metal vs stock MLX](../assets/stock-mlx.svg)

| Resolution | Backend | End-to-end wall time | Peak physical footprint |
|---|---|---:|---:|
| 1024×1280 | MFlux / MLX (default) | 53.87 s | 24.00 GiB |
| 1024×1280 | Anima Metal (Exact) | 48.28 s | 3.67 GiB |
| 2048×2048 | MFlux / MLX (default) | 222.88 s | 31.91 GiB |
| 2048×2048 | Anima Metal (Exact) | 213.23 s | 3.94 GiB |

M1 Max, 32 GB; Turbo v1.1, 8 steps, guidance 1, seed 42117, no quantization. One sequential run per backend at each resolution, MFlux first at 1024×1280 and Rust first at 2048×2048. Model files cached; native 2K uses block-chunk=1 and mlp-rows=4096. MFlux uses its default BF16 precision and memory settings; no low-RAM mode, custom kernels or FP16 compute override. Timing includes model loading and PNG saving, excluding queue time. Memory is the macOS peak physical footprint of the MFlux process (time -l) and the largest sequential Rust stage (proc_pid_rusage), not whole-system peak. The same seed produces different noise streams; this is a user-facing comparison, not an exact numerical equivalence test. Raw measurements: [1024×1280](stock-mlx-v11.json) · [2048×2048](stock-mlx-2k-v11.json).

<p align="center">
<a href="../examples/stock-rust.png"><img src="../examples/stock-rust.png" width="48%" alt="Anima Metal"></a>
<a href="../examples/stock-mlx.png"><img src="../examples/stock-mlx.png" width="48%" alt="MFlux / MLX"></a>
</p>

1024×1280 — Anima Metal (left) · MFlux / MLX (right).

<p align="center">
<a href="../examples/stock-2k-rust.png"><img src="../examples/stock-2k-rust.png" width="48%" alt="Anima Metal, 2048×2048"></a>
<a href="../examples/stock-2k-mlx.png"><img src="../examples/stock-2k-mlx.png" width="48%" alt="MFlux / MLX, 2048×2048"></a>
</p>

2048×2048 — Anima Metal (left) · MFlux / MLX (right).

### Reproduce the CLI comparison

Install MFlux 0.24.0 and MLX 0.32.4 in a separate Python environment. Run on an idle Mac with a local upstream Anima snapshot containing Turbo v1.1, Qwen and VAE. Tokenizer assets for the native engine are described in [setup](../docs/usage.md#quick-start). MFlux loads its own tokenizers.

```sh
python scripts/benchmark-stock-mlx.py target/release/anima-metal \
  ANIMA_SNAPSHOT QWEN_TOKENIZER T5_TOKENIZER examples/prompt.txt output/stock-comparison \
  --width 1024 --height 1280 --repeats 2
```

The script alternates run order, saves each completed result, captures OS memory and includes model loading and PNG saving. Use `--width 2048 --height 2048` for 2K. Optional `--mlx-quantize 4` and `--rust-mlp-bits 4` select different quantization schemes, not bit-equivalent weights. Do not interpret equal nominal bit labels as equal quality.

## Generated artwork

| Image | Resolution | Steps | Time | Peak |
|---|---:|---:|---:|---:|
| [Moonlit garden](../examples/garden.png) | 1024×1280 | 8 | 39.18 s | 3.95 GiB |
| [Conservatory](../examples/fullbody-native.png) | 1152×1536 | 8 | 58.61 s | 3.72 GiB |
| [Astronomer](../examples/astronomer.png) | 2048×2048 | 8 | 164.79 s | 3.94 GiB |
| [Botanical alchemist](../examples/botanical.png) | 2048×2048 | 4 | 103.02 s | 3.95 GiB |

Turbo v1.2 for the first three, Base v1.0 + turbo4 v3 LoRA for the last. [Garden report](garden.json) · [Conservatory report](fullbody-native.json) · [Astronomer report](astronomer-2k.json) · [Botanical report](vae-memory.json).

## Identical-output optimizations

![Decoder memory](../assets/memory.svg)

[Decoder measurements](vae-memory.json): same real 2048² latent; all eight PNGs byte-identical. Stock/reuse repeated in ABBA order. The memory reduction is for the VAE phase.

![Generation time](../assets/time.svg)

[Exact preset measurements](exact-optimization.json): Turbo v1.2, 1024×1280, 8 steps, seed 42117. One sequential pair with byte-identical PNGs.

## MLP quantization

![DiT memory by MLP precision](../assets/mlp-memory.svg)

<p align="center">
<a href="../examples/mlp-16.png"><img src="../examples/mlp-16.png" width="32%" alt="16-bit MLP"></a>
<a href="../examples/mlp-8.png"><img src="../examples/mlp-8.png" width="32%" alt="8-bit MLP"></a>
<a href="../examples/mlp-4.png"><img src="../examples/mlp-4.png" width="32%" alt="Selective 4-bit MLP"></a>
</p>

| MLP | DiT time | RGB MAE (/255) |
|---|---:|---:|
| 16-bit | 15.15 s | 0 |
| 8-bit | 15.76 s | 5.43 |
| Selective 4-bit | 25.31 s | 23.28 |

768×960, 8 steps, identical initial noise/context. Four protected blocks use 8-bit in selective 4-bit mode. [Measurements](mlp-precision.json).

## Historical MLX comparison

![DiT time for the initial Rust implementation and MLX](../assets/mlx-historical.svg)

<p align="center">
<a href="../examples/reference-rust.png"><img src="../examples/reference-rust.png" width="48%" alt="Initial Rust pipeline, 1024×1280"></a>
<a href="../examples/reference-mlx.png"><img src="../examples/reference-mlx.png" width="48%" alt="MLX reference, 1024×1280"></a>
</p>

Left: initial Rust implementation. Right: MLX reference. Same context and initial noise, 8 steps; RGB MAE 3.35/255 at 1024×1280. The [historical raw measurements](mlx-reference.json) predate the exact preset and later optimizations. MLX allocator memory and Rust OS physical footprint are not comparable.

## Reproduce the current-engine comparison

The optional [benchmark script](../scripts/benchmark-mlx.py) uses MFlux 0.24.0, MLX 0.32.4, NumPy and Pillow. It encodes a shared BF16 context, generates shared FP32 noise, alternates Rust/MLX in separate processes and uses the same OS memory counter. Both latents are decoded with the native VAE. Run on an idle Apple Silicon Mac using the checkpoints from [setup](../docs/usage.md#quick-start).

```sh
python scripts/benchmark-mlx.py target/release/anima-metal \
  QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER examples/prompt.txt output/comparison \
  --width 1024 --height 1280 --repeats 2
```

DIT must be in its original snapshot's `split_files/diffusion_models` directory. Create the output parent directory first. The full current-engine comparison is pending execution; the historical comparison above is retained separately.
