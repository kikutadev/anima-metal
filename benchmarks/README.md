# Benchmarks

Apple M1 Max, 32 GB. Generation time includes text, DiT, VAE and PNG saving; DiT and decoder comparisons are labeled separately. Memory uses the macOS lifetime peak physical footprint of each process; the full pipeline reports the largest phase. Historical timings were not load-controlled.

## Stock MFlux / MLX comparison (primary)

![Stock MLX and Anima Metal](../assets/stock-quant.svg)

| Precision | Anima Metal time | Stock MLX time | Anima Metal peak | Stock MLX peak |
|---|---:|---:|---:|---:|
| Dense | 41.96 s | 52.27 s | 3.67 GiB | 24.00 GiB |
| 8-bit | 46.24 s | 66.00 s | 2.83 GiB | 24.02 GiB |
| 4-bit | 52.55 s | 62.42 s | 2.47 GiB | 23.92 GiB |

M1 Max, 32 GB, Turbo v1.1, 1024×1280, 8 Euler steps, guidance 1, seed 42117. Unmodified standard MFlux CLI with its default compute and memory settings; only the documented quantization option selects Q8/Q4. All six PNGs are pixel-identical to their respective earlier runs. Same native Exact settings across precisions. One run per configuration under a common GPU lease; order alternated by precision. Different quantization coverage and random streams between engines, so this is a practical CLI comparison, not numerical equivalence. Model loading and PNG saving included; file cache and host load not isolated.

Native DiT times: 35.26 s (dense), 34.92 s (INT8), 36.79 s (INT4). GPU command spans: 33.47, 33.18, 35.29 s. No stable quantization-driven compute speedup established. INT4 setup took 8.77 s, compared with 22.78 s in the prior run; do not attribute variable load time to a kernel improvement.

[Raw current report](stock-native-v11.json) · [Generated images and reproduction](#stock-mflux--mlx). The controlled DiT study below is historical research, not the release baseline.

## Controlled DiT comparison (research)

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

## Stock MFlux / MLX

![Anima Metal vs stock MLX](../assets/stock-mlx.svg)

| Resolution | Backend | End-to-end wall time | Peak physical footprint |
|---|---|---:|---:|
| 1024×1280 | MFlux / MLX (default) | 55.82 s | 24.00 GiB |
| 1024×1280 | Anima Metal (Exact) | 45.79 s | 3.67 GiB |
| 2048×2048 | MFlux / MLX (default) | 222.88 s | 31.91 GiB |
| 2048×2048 | Anima Metal (Exact) | 213.23 s | 3.94 GiB |

M1 Max, 32 GB; Turbo v1.1, 8 steps, guidance 1, seed 42117, no quantization. Two sequential runs per backend at 1024×1280 (opposite order; mean reported), one at 2048×2048 (Rust first). At 1024×1280, wall times range 53.87–57.76 s for MLX and 43.29–48.28 s for native; each backend reproduces identical RGB pixels across its own two runs. Model files cached; native 2K uses block-chunk=1 and mlp-rows=4096. MFlux uses its default BF16 precision and memory settings; no low-RAM mode, custom kernels or FP16 compute override. Timing includes model loading and PNG saving, excluding queue time. Memory is the macOS peak physical footprint of the MFlux process (time -l) and the largest sequential Rust stage (proc_pid_rusage), not whole-system peak. The same seed produces different noise streams; this is a user-facing comparison, not an exact numerical equivalence test. Raw measurements: [1024×1280](stock-mlx-v11.json) · [repeat](stock-mlx-repeat-v11.json) · [2048×2048](stock-mlx-2k-v11.json).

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

[Current raw report](common-precision-v11.json). Historical unequal-preset measurements: [Q4](stock-mlx-q4-v11.json) · [Q8](stock-mlx-q8-v11.json); not an isolated precision comparison.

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
