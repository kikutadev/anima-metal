# Roadmap

- Maintain one standalone Rust/Metal engine and validate the documented CLI from a clean checkout.
- Prioritize end-to-end comparison against the unmodified MFlux CLI with its default precision and memory settings. Use the same checkpoint (MFlux 0.24.0 defaults to Turbo v1.1), prompt, resolution, steps and guidance; compare elapsed time, peak process physical footprint and output images. Native and MLX seeds use different random streams. 1024×1280 repeated in opposite order; 2048², Q4 and Q8 results and images recorded. Next: compare MFlux low-RAM and prequantized loading separately; repeat 2048² if needed. Keep controlled DiT-only measurements separate.
- Benchmark current Rust/Metal and MLX (MFlux reference) with the same Turbo v1.2 checkpoint, BF16 text context, FP32 initial noise, Euler schedule and resolution. Alternate repeated runs under one GPU lease, capture DiT wall time and macOS peak physical footprint with the same OS API, and decode using a common VAE for quality comparison. Publish raw results and readable charts. The runner and OS counter are prepared; full execution has not yet been verified.
- Publish source after licensing and distribution review.
- Research: [native 4K generation](research-4k.md).
