# Benchmarks

## Stock MFlux / MLX

![Generation time and peak memory](../assets/stock-quant.png)

| Resolution | Anima Metal / MLX precision | Time (Metal / MLX) | Peak memory (Metal / MLX) |
|---|---|---:|---:|
| 1024×1280 | Dense / BF16 | 41.96 / 52.27 s | 3.67 / 24.00 GiB |
| 1024×1280 | MLP INT8 / Q8 | 46.24 / 66.00 s | 2.83 / 24.02 GiB |
| 1024×1280 | Selective MLP INT4 / Q4 | 52.55 / 62.42 s | 2.47 / 23.92 GiB |
| 2048×2048 | Dense / BF16 | 213.23 / 222.88 s | 3.94 / 31.91 GiB |

M1 Max (32 GB), Anima Turbo v1.1, 8 steps, guidance 1, seed 42117. MFlux 0.24.0 / MLX 0.32.4 uses the standard CLI and default compute/memory settings, with the documented quantization flag only for Q8/Q4. Anima Metal uses the Exact preset. Its 2K run uses block-chunk=1 and mlp-rows=4096.

Time includes model loading through PNG saving. Memory is the macOS peak physical footprint of the MLX process or the largest sequential native phase, not whole-system peak. Each row is one run per backend; the 2K pair is from an earlier engine revision. Cache and host load were not isolated. Native quantization covers only MLP weights (four blocks retain INT8 in INT4 mode); MLX quantizes eligible layers at load time. Compute precision and random streams differ.

[1024×1280 raw report](stock-native-v11.json) · [2K raw report](stock-mlx-2k-v11.json) · [Earlier runs and research](#research-and-earlier-measurements)

### Measurement protocol

- Hardware: Apple M1 Max, 32 GB unified memory.
- Checkpoints: `anima-turbo-v1.1.safetensors`, `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors`. The raw report includes SHA-256 hashes for the weights, prompt and native executable.
- Workload: [prompt](../examples/prompt.txt), 8 steps, guidance 1, seed 42117, batch size 1. Native uses Euler and Exact for all three precisions; only the MLP weight precision changes. For the 1024×1280 comparison, block chunk 2, MLP rows 5120, 512 context tokens, fused GELU/residual, direct attention and encoder reuse are identical.
- Baseline: MFlux 0.24.0 and MLX 0.32.4, unmodified standard CLI. No custom kernels, low-RAM option, compute precision override or prequantized checkpoint. The only precision option is `--quantize 8` or `--quantize 4`.
- Run order for the latest sweep: INT8 native → MLX; Q4 MLX → native; dense native → MLX. Sequential execution under one GPU lease. One run per configuration; disk cache and other host load were not fully controlled.
- Time: /usr/bin/time -l wall clock, including weight loading, text encoder, denoising, VAE and PNG output. Excludes queue waiting. Memory: macOS peak physical footprint in GiB (2^30 bytes), not allocator peak, RSS or whole-system peak. Native runs stages in separate processes and reports the largest stage; MFlux uses a single process.

### Time by phase (1024×1280)

Anima Metal, seconds:

| MLP precision | Text encoder | DiT setup | DiT loop | VAE | End-to-end | DiT GPU command spans |
|---|---:|---:|---:|---:|---:|---:|
| 16-bit | 0.81 | 2.21 | 35.26 | 3.61 | 41.96 | 33.47 |
| 8-bit | 5.44 | 1.95 | 34.92 | 3.55 | 46.24 | 33.18 |
| 4-bit | 2.97 | 8.77 | 36.79 | 3.96 | 52.55 | 35.29 |

MFlux / MLX, seconds:

| Precision | Reported generation time | Other wall time | End-to-end |
|---|---:|---:|---:|
| BF16 | 37.79 | 14.48 | 52.27 |
| Q8 | 47.81 | 18.19 | 66.00 |
| Q4 | 47.84 | 14.58 | 62.42 |

MLX's reported generation timer is not identical to the native DiT GPU timer. The end-to-end column is the primary cross-engine comparison. Native GPU command spans are 33.47 / 33.18 / 35.29 s for dense / INT8 / INT4. Quantization reduces resident weight memory but has not established a consistent GPU compute speedup. The previous INT4 setup took 22.78 s; the latest took 8.77 s. This load-time variation should not be attributed to a faster kernel.

### Precision and repeatability

Native uses FP16 computation with FP32 attention aggregation; MFlux uses default BF16 computation. Native INT8/INT4 targets MLP projections, whereas MFlux quantizes eligible layers during loading. Native selective INT4 retains four blocks at INT8. Thus the stock CLI comparison measures usable configurations, not equal quantization coverage or bit-identical arithmetic. Different random-number generators also mean the same seed does not imply the same image across engines.

The latest six outputs are pixel-identical to the respective earlier configurations, so their previously recorded mean absolute RGB errors relative to each engine's own dense output remain valid:

| Precision | Anima Metal RGB MAE / 255 | MLX RGB MAE / 255 |
|---|---:|---:|
| Dense | 0 | 0 |
| 8-bit | 9.40 | 30.41 |
| 4-bit | 29.08 | 37.37 |

MAE measures pixel differences, not aesthetic quality. All output images are included below. Earlier dense repeats, controlled DiT tests and kernel experiments are reported separately in the research sections.

## Generated images

| | Dense | 8-bit | 4-bit |
|---|---|---|---|
| Anima Metal | ![Dense](../examples/stock-rust.png) | ![INT8](../examples/stock-q8-rust.png) | ![INT4](../examples/stock-q4-rust.png) |
| MFlux / MLX | ![BF16](../examples/stock-mlx.png) | ![Q8](../examples/stock-q8-mlx.png) | ![Q4](../examples/stock-q4-mlx.png) |

All six 1024×1280 outputs reproduce the pixels of their respective earlier runs.

### 2048×2048

| Anima Metal | MFlux / MLX |
|---|---|
| [![2K native](../examples/stock-2k-rust.png)](../examples/stock-2k-rust.png) | [![2K MLX](../examples/stock-2k-mlx.png)](../examples/stock-2k-mlx.png) |

## Reproduce

Install MFlux 0.24.0 and MLX 0.32.4. Use an idle Apple Silicon Mac and a local upstream Anima snapshot containing Turbo v1.1, Qwen and VAE. See [tokenizer setup](../docs/usage.md#quick-start). Create the output parent directory first.

```sh
python scripts/benchmark-stock-mlx.py target/release/anima-metal \
  ANIMA_SNAPSHOT QWEN_TOKENIZER T5_TOKENIZER examples/prompt.txt output/stock-comparison \
  --width 1024 --height 1280 --repeats 2
```

Use `--mlx-quantize 8 --rust-mlp-bits 8` (or 4 for both) for quantized configurations, or `--width 2048 --height 2048` for 2K. The runner alternates engine order. Equal bit labels do not imply equal quantization coverage or quality.

## Research and earlier measurements

These experiments are retained for reproducibility. They are not the current stock CLI baseline.

### Controlled DiT comparison (research)

![DiT speed and memory with matched inputs and MLP precision](../assets/controlled-precision.svg)

| MLP precision | Anima Metal DiT | MLX DiT | Anima Metal peak | MLX peak | RGB MAE vs own dense (native / MLX) |
|---|---:|---:|---:|---:|---:|
| 16-bit | 37.50 s | 32.26 s | 3.67 GiB | 4.84 GiB | 0 / 0 |
| INT8 | 34.32 s | 36.29 s | 2.83 GiB | 4.02 GiB | 6.94 / 8.43 |
| Selective INT4 | 35.03 s | 38.41 s | 2.48 GiB | 3.64 GiB | 32.77 / 38.08 |

M1 Max, Turbo v1.1, 1024×1280, 8 Euler steps. Identical checkpoint, initial FP32 noise, BF16 text context, schedule and common VAE. MLX 0.32.4 / MFlux 0.24.0 use standard MLX kernels, FP16 attention/MLP and a 1 GiB allocator cache limit. Both engines quantize the same 56 MLP projections using groups of 64; the selective INT4 mode retains blocks 0, 1, 26 and 27 at INT8. Quantization formats and attention arithmetic still differ. The MLX configuration here is **not** the stock end-to-end CLI. Both peak values are macOS process lifetime physical footprint measured using proc_pid_rusage. Setup and decoding are excluded from the DiT times. One run per configuration, sequential under one GPU lease; cache and host load were not isolated. Native GPU command spans were 32.57, 32.61 and 33.29 s for dense, INT8 and INT4: the wall-clock quantization advantage in this pass does not establish a GPU-compute speedup.

| | 16-bit | INT8 | Selective INT4 |
|---|---|---|---|
| Anima Metal | ![Dense](../examples/controlled-rust-16.png) | ![INT8](../examples/controlled-rust-8.png) | ![INT4](../examples/controlled-rust-4.png) |
| MLX | ![Dense](../examples/controlled-mlx-16.png) | ![INT8](../examples/controlled-mlx-8.png) | ![INT4](../examples/controlled-mlx-4.png) |

The common-input experiment also evaluated K=64 quantized tiling and one-projection FP16 staging. They produced bit-identical native latents and PNGs versus the existing quantized path, but increased DiT wall time (INT8: 34.32 → 35.22 s; INT4: 35.03 → 41.06 s). They remain opt-in research only; the default path is unchanged. The staging workspace is 32 MiB. The isolated projection benchmark uses real weights and five measured repeats; its apparent gains did not generalize to the full model.

[Raw controlled report](controlled-precision-v11.json) · [Projection experiments](quant-projection-v11.json) · [GPU-timestamp kernel sweep](quant-kernel-sweep-v11.json). The latter measures FP16 vector unpack, double-buffered tiles and hardware fragment loading against the existing kernels (seven repetitions after warmup). None is consistently faster across shapes; they are not enabled in production. The exact checkpoint BF16-to-FP16 lookup conversion reduced a synthetic 32 MiB conversion from 14.865 to 9.212 ms (median of eight; all 65,536 BF16 patterns verified). This is a loading microbenchmark, not an end-to-end improvement claim.

To reproduce the controlled comparison, install MFlux 0.24.0 and MLX 0.32.4 and run:

```sh
python scripts/benchmark-mlx.py target/release/anima-metal \
  QWEN_CHECKPOINT ANIMA_CHECKPOINT VAE_CHECKPOINT \
  QWEN_TOKENIZER T5_TOKENIZER examples/prompt.txt output/controlled \
  --width 1024 --height 1280 --steps 8 --repeats 2
```

The checkpoint must be in the upstream snapshot's split_files/diffusion_models directory. The runner alternates configuration order between repetitions and captures the same inputs and OS memory metric. Add `--adaptive` to reproduce the rejected experimental paths.

### Earlier dense CLI runs

![Anima Metal vs stock MLX](../assets/stock-mlx.svg)

| Resolution | Backend | End-to-end wall time | Peak physical footprint |
|---|---|---:|---:|
| 1024×1280 | MFlux / MLX (default) | 55.82 s | 24.00 GiB |
| 1024×1280 | Anima Metal (Exact) | 45.79 s | 3.67 GiB |
| 2048×2048 | MFlux / MLX (default) | 222.88 s | 31.91 GiB |
| 2048×2048 | Anima Metal (Exact) | 213.23 s | 3.94 GiB |

M1 Max, 32 GB; Turbo v1.1, 8 steps, guidance 1, seed 42117, no quantization. Two sequential runs per backend at 1024×1280 (opposite order; mean reported), one at 2048×2048 (Rust first). At 1024×1280, wall times range 53.87–57.76 s for MLX and 43.29–48.28 s for native; each backend reproduces identical RGB pixels across its own two runs. Model files cached; native 2K uses block-chunk=1 and mlp-rows=4096. MFlux uses its default BF16 precision and memory settings; no low-RAM mode, custom kernels or FP16 compute override. Timing includes model loading and PNG saving, excluding queue time. Memory is the macOS peak physical footprint of the MFlux process (time -l) and the largest sequential Rust stage (proc_pid_rusage), not whole-system peak. The same seed produces different noise streams; this is a user-facing comparison, not an exact numerical equivalence test. Raw measurements: [1024×1280](stock-mlx-v11.json) · [repeat](stock-mlx-repeat-v11.json) · [2048×2048](stock-mlx-2k-v11.json).


### Previous stock CLI precision comparison

Historical single-run sweep before checkpoint conversion optimization.

| Backend | Precision | End-to-end time | Peak physical footprint | DiT time (native) | RGB MAE vs own dense /255 |
|---|---|---:|---:|---:|---:|
| MFlux / MLX | BF16 | 54.98 s | 24.01 GiB | — | — |
| MFlux / MLX | Q8 | 83.58 s | 24.01 GiB | — | 30.41 |
| MFlux / MLX | Q4 | 89.93 s | 24.00 GiB | — | 37.37 |
| Anima Metal | Dense (Exact) | 41.85 s | 3.67 GiB | 34.15 s | — |
| Anima Metal | MLP INT8 (Exact) | 44.50 s | 2.83 GiB | 35.64 s | 9.40 |
| Anima Metal | Selective MLP INT4 (Exact) | 73.82 s | 2.47 GiB | 36.93 s | 29.08 |

1024×1280, Turbo v1.1, seed 42117, guidance 1, 8 steps. One sequential run per configuration under the same GPU lease; normalized prompt, checkpoint hashes, native binary and effective native settings verified. All native modes use the same fused MLP epilogues, direct attention, large tiles, FP32 attention aggregation and encoder reuse. All execute 5,704 dispatches in 112 encoders. The native INT4 setup took 22.78 s versus 2.18 s for INT8 and 3.00 s for dense; the file-cache and host-load effects have not been isolated. Do not treat a single end-to-end result as a stable latency ranking. Native INT4 and INT8 outputs are pixel-identical to their earlier unfused versions.

MFlux uses its stock BF16 compute and quantizes eligible transformer layers at load time; native uses mainly FP16 compute and quantizes only MLP weights (four protected blocks remain INT8 in INT4 mode). Different quantization scopes and random streams: this is a practical CLI comparison, not equal numerical precision. The OS process footprint includes initialization; no prequantized checkpoint or low-RAM mode was tested. MAE measures pixel changes relative to each engine's own dense output, not subjective quality.

| | Dense | 8-bit | 4-bit |
|---|---|---|---|
| Anima Metal | ![Dense](../examples/stock-rust.png) | ![INT8](../examples/stock-q8-rust.png) | ![INT4](../examples/stock-q4-rust.png) |
| MFlux / MLX | ![BF16](../examples/stock-mlx.png) | ![Q8](../examples/stock-q8-mlx.png) | ![Q4](../examples/stock-q4-mlx.png) |

[Historical raw report](common-precision-v11.json). Historical unequal-preset measurements: [Q4](stock-mlx-q4-v11.json) · [Q8](stock-mlx-q8-v11.json); not an isolated precision comparison.

### Generated artwork (Turbo v1.2 and base + LoRA)

| Image | Resolution | Steps | Time | Peak |
|---|---:|---:|---:|---:|
| [Moonlit garden](../examples/garden.png) | 1024×1280 | 8 | 39.18 s | 3.95 GiB |
| [Conservatory](../examples/fullbody-native.png) | 1152×1536 | 8 | 58.61 s | 3.72 GiB |
| [Astronomer](../examples/astronomer.png) | 2048×2048 | 8 | 164.79 s | 3.94 GiB |
| [Botanical alchemist](../examples/botanical.png) | 2048×2048 | 4 | 103.02 s | 3.95 GiB |

Turbo v1.2 for the first three, Base v1.0 + turbo4 v3 LoRA for the last. [Garden report](garden.json) · [Conservatory report](fullbody-native.json) · [Astronomer report](astronomer-2k.json) · [Botanical report](vae-memory.json).

### Identical-output optimizations

![Decoder memory](../assets/memory.svg)

[Decoder measurements](vae-memory.json): same real 2048² latent; all eight PNGs byte-identical. Stock/reuse repeated in ABBA order. The memory reduction is for the VAE phase.

![Generation time](../assets/time.svg)

[Exact preset measurements](exact-optimization.json): Turbo v1.2, 1024×1280, 8 steps, seed 42117. One sequential pair with byte-identical PNGs.

### MLP quantization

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

### Historical MLX comparison

![DiT time for the initial Rust implementation and MLX](../assets/mlx-historical.svg)

<p align="center">
<a href="../examples/reference-rust.png"><img src="../examples/reference-rust.png" width="48%" alt="Initial Rust pipeline, 1024×1280"></a>
<a href="../examples/reference-mlx.png"><img src="../examples/reference-mlx.png" width="48%" alt="MLX reference, 1024×1280"></a>
</p>

Left: initial Rust implementation. Right: MLX reference. Same context and initial noise, 8 steps; RGB MAE 3.35/255 at 1024×1280. The [historical raw measurements](mlx-reference.json) predate the exact preset and later optimizations. MLX allocator memory and Rust OS physical footprint are not comparable.
