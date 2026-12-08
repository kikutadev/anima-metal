# Benchmarks

Apple M1 Max (32 GB unified memory). Wall-clock generation includes text, DiT and VAE/PNG. Memory is maximum phase physical footprint, not system RAM; GPU allocations are reported separately. Historical runs were not load-controlled and do not establish speedup ratios.

| Model / mode | Resolution | Steps | Wall (s) | Physical peak (GiB) | PNG (MiB) | Image quality |
|---|---:|---:|---:|---:|---:|---|
| Turbo v1.2 dense | 1024×1280 | 8 | 39.18 | 3.95 | 1.73 | [Illustration](../examples/garden.png) |
| Turbo v1.2 exact | 1152×1536 | 8 | 58.61 | 3.72 | 2.78 | [Full body](../examples/fullbody-native.png) |
| Turbo v1.2 fixed 4K, dense, original RoPE | 3072×4096 | 8 | 955.34 | 5.29 | 21.26 | [Failed: no subject](../examples/fullbody-fixed4k-failure.jpg) |
| Turbo v1.2 full-frame refinement from re-encoded RGB | 3072×4096 | 1 | 93.65 | 5.20 | 14.26 | Original line structure maintained; no new fine-detail claim |

A separate fixed-grid 4K experiment with Base v1.0 + 4step v3 LoRA, ER-SDE, spectral RoPE and mixed/sparse attention completed in 242.67 s (5.20 GiB peak, 19.86 MiB PNG). It formed the subject and background but duplicated limbs; it is not a quality-ready preset or a controlled speed comparison.

The refinement excludes native image generation (58.61 s) and reference MLX re-encoding (24.33 s), which is not part of the standalone engine. The fixed-grid 4K run used full DiT attention and pooled VAE (pool8); it is an execution result, not a successful artwork. See the native [report](fullbody-native.json), [4K failure report](fixed4k-dense.json), and [refinement report](reencoded-refine.json).

## Reproduce the fixed 4K control

Use the model files listed in the README and `examples/fullbody-prompt.txt`:

```sh
target/release/anima-metal generate QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER \
  examples/fullbody-prompt.txt 3072 4096 8 52917 output.png \
  --preset=exact --sampler=euler --block-chunk=1 --mlp-rows=4096 \
  --attention-head-chunk=2 --fast-vae --vae-reuse --vae-packed-kv \
  --vae-queries=32 --vae-query-chunk=256 --vae-pool-kv=8 --vae-strip-rows=128 --keep-latent
```

Do not use this configuration as a quality preset. No original image, latent interpolation or local editing is involved. The report records all eight fixed-resolution steps.

## Exact optimizations

[Raw measurements](exact-optimization.json), Turbo v1.2, 1024×1280, 8 steps, seed 42117. Dense control 53.92 s, exact preset 46.57 s; PNG SHA-256 identical. One sequential pair, not load-controlled.

## Decoder buffer reuse

[Raw measurements](vae-memory.json), same real 2048² latent. Stock decoder peak physical footprint 3.02 GiB; buffer reuse 2.27 GiB, reproduced on repeat. All eight decoded PNGs were byte-identical. This is the decoder phase, not an end-to-end memory reduction.

## MLX reference

[Fixed-context, fixed-noise measurements](mlx-reference.json). Historical initial Rust DiT versus MLX DiT, 8 steps:

| Resolution | Rust DiT | MLX DiT | RGB MAE (/255) |
|---|---:|---:|---:|
| 512×640 | 21.21 s | 4.59 s | 2.51 |
| 768×960 | 25.11 s | 11.42 s | 4.37 |
| 1024×1280 | 32.89 s | 22.73 s | 3.35 |

This comparison predates later optimizations; MLX was faster in these runs. The MLX allocator peak and Rust physical footprint are different measures and are not directly compared. Current-engine comparative benchmarking remains on the roadmap.

## Gallery reports

[Garden](garden.json) · [Full body](fullbody-native.json) · [Astronomer 2K](astronomer-2k.json) · [Botanical alchemist](vae-memory.json) · [Progressive 4K](progressive4k.json) · [Fixed 4K with RoPE 768](fixed4k-position768.json).

## Exact optimizations

[Raw measurements](exact-optimization.json), Turbo v1.2, 1024×1280, 8 steps, seed 42117. Dense control 53.92 s, exact preset 46.57 s; PNG SHA-256 identical. One sequential pair, not load-controlled.

## Decoder buffer reuse

[Raw measurements](vae-memory.json), same real 2048² latent. Stock decoder peak physical footprint 3.02 GiB; buffer reuse 2.27 GiB, reproduced on repeat. All eight decoded PNGs were byte-identical. This is the decoder phase, not an end-to-end memory reduction.

## MLX reference

[Fixed-context, fixed-noise measurements](mlx-reference.json). Historical initial Rust DiT versus MLX DiT, 8 steps:

| Resolution | Rust DiT | MLX DiT | RGB MAE (/255) |
|---|---:|---:|---:|
| 512×640 | 21.21 s | 4.59 s | 2.51 |
| 768×960 | 25.11 s | 11.42 s | 4.37 |
| 1024×1280 | 32.89 s | 22.73 s | 3.35 |

This comparison predates later optimizations; MLX was faster in these runs. The MLX allocator peak and Rust physical footprint are different measures and are not directly compared. Current-engine comparative benchmarking remains on the roadmap.

## Gallery reports

[Garden](garden.json) · [Full body](fullbody-native.json) · [Astronomer 2K](astronomer-2k.json) · [Botanical alchemist](vae-memory.json) · [Progressive 4K](progressive4k.json) · [Fixed 4K with RoPE 768](fixed4k-position768.json).
