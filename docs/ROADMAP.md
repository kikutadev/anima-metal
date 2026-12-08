# Roadmap

- Maintain one standalone Rust/Metal engine and validate the documented CLI from a clean checkout.
- Benchmark current Rust/Metal and MLX (MFlux reference) with the same Turbo v1.2 checkpoint, BF16 text context, FP32 initial noise, Euler schedule and resolution. Alternate repeated runs under one GPU lease, capture DiT wall time and macOS peak physical footprint with the same OS API, and decode using a common VAE for quality comparison. Publish raw results and readable charts. The runner and OS counter are prepared; full execution has not yet been verified.
- Publish source after licensing and distribution review.
- Research: [native 4K generation](research-4k.md).
