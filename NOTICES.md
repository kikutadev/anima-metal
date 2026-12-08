# Notices

The inference backend is authored for this project. The matrix fragment mapping and prior native attention code reuse our P-Image-OSS work and MLX-derived fragment conventions. Retain the complete notices in LICENSE.p-image-oss and MLX-LICENSE; MLX is not linked at runtime. Project source is licensed under the [MIT License](LICENSE). The upstream notices remain in force.

Architecture and reference research (not bundled as runtime dependencies):
- [Anima](https://huggingface.co/circlestone-labs/Anima) — original model and separate model license.
- [Anima Studio](https://github.com/sm079/anima-studio) — tiled GEMM and fused epilogues.
- [Metal FlashAttention](https://github.com/philipturner/metal-flash-attention) — online attention and precision policy.
- [MLX](https://github.com/ml-explore/mlx) — reference implementation and fragment mapping.
- [ER-SDE](https://arxiv.org/abs/2309.06169), ComfyUI and MFlux Anima sampler — solver reference; independently implemented in Rust/Metal.
- [sorryhyun/anima-turbo-4step](https://huggingface.co/sorryhyun/anima-turbo-4step) — separately obtained LoRA used for measured examples; its weights are not distributed.
- [Comfy Quants](https://github.com/Comfy-Org/comfy-quants) — selective quantization research.

Cargo dependencies are listed and locked in Cargo.toml and Cargo.lock; their licenses remain those of their respective authors. Review the dependency notices again before any binary distribution. No checkpoints, downloaded tokenizer assets, third-party reference clones or old Python/MLX inference code are included in the repository.
