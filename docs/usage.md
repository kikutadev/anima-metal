# Anima Metal

Independent Rust and Metal inference for Anima Base and Turbo on Apple Silicon.
[日本語](usage.ja.md)


From text to PNG locally: Qwen3, Anima's text adapter, 28 transformer blocks, Euler/ER-SDE samplers and single-image VAE. No MLX, MPS, Python or Swift inference runtime. Original BF16 model checkpoints are read directly; the optional INT8 MLP mode quantizes at load time.

## Quick start

Apple Silicon Mac, Xcode Command Line Tools, Rust/Cargo. Tested on M1 Max (32 GB); no claim of support for every Mac. Build from the source directory:

```sh
cargo build --release --locked
target/release/anima-metal --help
```

Obtain the following model assets separately from their original publishers. These are the revisions used for the measured examples.

| Asset | Repository and revision | Relative file |
|---|---|---|
| DiT | [Anima](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101) | split_files/diffusion_models/anima-turbo-v1.2.safetensors |
| Qwen and VAE | [Anima](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30) | split_files/text_encoders/qwen_3_06b_base.safetensors; split_files/vae/qwen_image_vae.safetensors |
| Qwen tokenizer | [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) | tokenizer.json |
| T5 tokenizer | [T5 v1.1 XXL](https://huggingface.co/google/t5-v1_1-xxl/tree/3db67ab1af984cf10548a73467f0e5bca2aaaeb2) | tokenizer assets only (no T5 model weights) |

For a T5 snapshot without tokenizer.json, optionally install Transformers and SentencePiece in a separate Python environment and run `python prepare-tokenizer.py /path/to/t5-snapshot t5-tokenizer.json`. Once the JSON is prepared, inference needs no Python.

```sh
target/release/anima-metal generate \
  qwen_3_06b_base.safetensors anima-turbo-v1.2.safetensors \
  qwen_image_vae.safetensors qwen-tokenizer.json t5-tokenizer.json \
  examples/prompt.txt 1024 1280 8 42117 output.png
```

The executable runs text, denoise and decode in separate native processes, releasing each phase's GPU allocations before the next. Output includes a JSON timing and memory report. Native RNG uses SplitMix64 + Box–Muller; a seed is not equivalent to an MLX/PyTorch seed.

## ComfyUI

Install directly in ComfyUI's custom_nodes directory:

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/kikutadev/anima-metal.git
cd anima-metal
cargo build --release --locked
```

For an existing checkout outside ComfyUI, link its `comfyui_anima_metal` subdirectory into custom_nodes instead. Use only one installation. Restart ComfyUI.

Place the checkpoints in the usual `models/diffusion_models`, `models/text_encoders`, `models/vae`, and `models/loras` directories. Set `ANIMA_METAL_BIN` if the executable is outside `target/release`.

### Standard sampler workflow

Open [ksampler.json](../comfyui_anima_metal/workflows/ksampler.json) in the editor or use [the API graph](../comfyui_anima_metal/workflows/ksampler-stock-clip-api.json). Select a BF16 Anima DiT in Anima Metal Model, the Qwen encoder in CLIPLoader, and Qwen Image VAE in VAELoader. The standard CLIPLoader auto-detects Anima Qwen with type stable_diffusion. Use a 16-channel single-frame latent (EmptyHunyuanLatentVideo, length 1), ordinary KSampler, and VAEDecode. Euler and ER-SDE with simple schedule are verified. Base/Aesthetic use CFG 4.5; distilled Turbo typically uses CFG 1. For the [Turbo 4step v3 LoRA workflow](../comfyui_anima_metal/workflows/ksampler-turbo-lora.json) ([API](../comfyui_anima_metal/workflows/ksampler-turbo-lora-api.json)), select the adapter in ordinary LoraLoaderModelOnly, use strength 1, ER-SDE/simple, 4 steps and CFG 1. The sampler controls noise and sigmas; the native process owns DiT weights, velocity prediction and the context KV cache. Stock CLIP and VAE are ComfyUI operations. Alternatively, select **Anima Metal VAE Loader (Decode Only)** in [the native-VAE workflow](../comfyui_anima_metal/workflows/ksampler-native-vae.json) ([API](../comfyui_anima_metal/workflows/ksampler-native-vae-api.json)). It sends unnormalized single-frame Wan21 latents directly to native Metal and returns float32 RGB, without PNG quantization. Batches are capped at 32 images and 16 Mi pixels; prepared layer weights are shared in groups of up to 1 Mi pixels (or one larger image). VAEEncode and VAEDecodeTiled are not supported by this loader. Real 384×512 two-image decode matches single-image RGB floats and the previous normalized-latent PNG exactly. Six actual standard sampler graphs with two LoRAs passed.

Connect ordinary LoraLoaderModelOnly nodes in sequence after Anima Metal Model, or use the chainable Anima Metal LoRA inputs. Ordinary matrix-factor LoRA including the Anima LLM adapter is supported; arbitrary model hooks, ControlNet, LoHa/LoKr/DoRA and separate native Qwen weight patches are not supported. Native text conditions must be encoded using the same patched MODEL that is sampled. Other samplers and controls have not been qualified.

### Fully native text and generation

For [native text encoding](../comfyui_anima_metal/workflows/ksampler-api.json) or [the independent generator](../comfyui_anima_metal/workflows/generate.json), additionally set these before starting ComfyUI:

```sh
export ANIMA_METAL_QWEN_TOKENIZER=/path/to/qwen-tokenizer.json
export ANIMA_METAL_T5_TOKENIZER=/path/to/t5-tokenizer.json
```

Anima Metal Generate runs the native encoder, sampler and VAE, returning IMAGE and Wan21 LATENT batches. The standard MODEL path with stock CLIP does not require these tokenizer files.

### Verification

Real ComfyUI 0.37.0 API regressions use Base v1.0, 256×256, 2 steps, seed 42 and two real LoRAs (Turbo LoRA v0.2 and Highres/Aesthetic Boost). Single/batch parity, strength-zero identity, nonzero output change, and ordinary LoraLoaderModelOnly versus custom adapter parity pass. Native velocity matches one-step native CLI results exactly on three matched-input cases, including a geometry change. Stock CLIP weighted text and ER-SDE work, including the six-graph combined standard-LoRA regression without external tokenizer files; the corresponding stock CPU MODEL comparison differs by RGB MAE 8.954/255 on one two-step image (not aesthetic equivalence). Aesthetic v1.1 also completed two 768×1024, 24-step KSampler renders. See `scripts/check-comfyui.py --help`, `scripts/check-predictor.py --help`, and `python3 -m unittest discover -s comfyui_anima_metal/tests`. No general speedup is claimed.

## Generate several variations

Keep one prompt, size and step count; vary the seeds:

```sh
target/release/anima-metal generate-batch \
  qwen_3_06b_base.safetensors anima-turbo-v1.2.safetensors \
  qwen_image_vae.safetensors qwen-tokenizer.json t5-tokenizer.json \
  examples/prompt.txt 768 960 8 42117,42118 variations
```

Text encoding and DiT weights are loaded once; each seed uses the same GPU workspace in sequence. The DiT process exits before per-image VAE decoding. Outputs are named by seed and accompanied by report.json. A new output directory is required; 1–32 unique seeds. The mode is sequential, not simultaneous tensor batching. Different prompts or dimensions require separate calls. Peak memory values in the denoise report are process lifetime peaks, not independent per-image peaks.

## Exact-rounding experiment
Pass `--preset=exact` to generate or generate-batch to enable fused MLP epilogues, direct tensor layouts, 64-query attention tiles, larger MLP tiles where applicable, reused compute encoders, and vectorized VAE. The preset preserves FP32 attention aggregation and can be combined with `--mlp-bits=8` or `--mlp-bits=4`; weight quantization remains approximate. It is experimental, not the default. The JSON reports Metal GPU command spans separately from CPU dispatch encoding and wall time.

## Negative guidance (experimental)
`--negative-prompt=FILE --nag-scale=3 --nag-steps=4` enables native attention-space negative guidance for Turbo CFG=1. The positive query is shared and negative text K/V is cached; no second full transformer pass. The mode intentionally changes the generated artwork. `--nag-tau` and `--nag-alpha` control normalization and blending. Zero scale/alpha/steps disables it.

## Standard classifier-free guidance and style LoRA

Use the non-distilled Base checkpoint, 30–50 steps, dense weights and normal guidance:

```sh
--preset=exact --mlp-bits=16 --sampler=er_sde --cfg=4.5 --negative-prompt=negative.txt \
--lora=style.safetensors --lora-scale=0.8 --lora=detail.safetensors --lora-scale=0.35
```

CFG>1 performs two DiT predictions per step with separate positive and negative K/V caches, shared model and scratch workspace, and FP32 velocity guidance in the Euler or ER-SDE update. Use a negative prompt file (empty text is allowed). It does not use NAG in this mode. Fixed-grid dense exact inference with KV cache is supported. Each LoRA defaults to scale 1, and conventional DiT block down/up/alpha tensors in FP16/BF16/FP32 are supported. Overlapping adapters are combined by concatenating ranks and scaling their up matrices in FP32; one BF16 rounding is applied before optional FP16 weight conversion. No merged checkpoint is written. All targets must be recognized and loaded; output JSON records the list. Anima LLM-adapter linear targets are supported in the text phase; separate Qwen weights, LoKr and LoHa are not supported. Standalone encode and denoise must use matching LoRA settings. The native generate command handles both phases automatically.

Use `anima-metal inspect-lora DIT LORA SCALE` to check target mapping, tensor shapes, dtypes and alpha without opening Metal. Conventional down/up and PEFT A/B keys are accepted. This is a structural check, not a render-quality test.

## Four-step LoRA (experimental)
Use the Base v1.0 checkpoint from the Anima revision above and obtain [turbo4 v3](https://huggingface.co/sorryhyun/anima-turbo-4step/tree/67a5ce82b01cd84a3913d3e6b6ded6c62e4c61a3) separately. In the generate command select 4 steps and add:

```sh
--preset=exact --sampler=er_sde --lora=anima_turbo_4step_v3.safetensors --lora-scale=1
```

GPU load-time folding supports conventional block down/up/alpha adapters, not arbitrary LoRA formats. All 364 targets in this adapter were loaded. Euler remains the default. Native random streams differ from ComfyUI. The 2K example uses Turbo v1.2, 8 steps, `--preset=exact --block-chunk=1 --mlp-rows=4096`.

## Bounded GPU commands (experimental)
`--vae-queries=32 --vae-query-chunk=4096` selects the wider VAE attention tile and splits query rows while keeping full K/V context. `--attention-head-chunk=4 --preset=exact` splits self-attention heads into separate commands. Both are opt-in; no isolated speedup claim. `generate --keep-latent` retains OUTPUT.f32 before decode, so a failed VAE can be retried via decode.

## Performance controls

| Option | Purpose |
|---|---|
| default | Dense FP16/BF16 arithmetic, FP32 accumulation, cached text K/V |
| --mlp-bits=8 | Optional reduced-weight-memory MLP; approximate |
| --mlp-bits=4 | Experimental selective INT4 MLP (4 protected blocks use INT8); slower in measured case, larger image differences |
| --mlp-rows=1024 | Bound MLP intermediate storage by processing independent rows |
| --fused-gelu | Optional fused dense MLP activation, same rounding |
| --half-pv | Optional mixed-precision Self-Attention; approximate |
| --block-chunk=2 | Default bounded GPU scheduling |

Additional experimental exact-rounding options: `--fused-residual --direct-attention --fast-vae`. With `--fused-gelu`, the DiT combination matches existing dense PNGs at 768×960 and 1024×1280; VAE separately matches for fixed latents. Speed is not uniformly better. `--shape-quant` selects shape-specific packed loads; tested at 768×960 for INT8 and selective INT4 with exact respective prior outputs. See benchmark data; all remain opt-in.

## Inspect a generation plan

```sh
target/release/anima-metal plan 1024 1280 8 --preset=exact
```

Prints the DiT grid, token count, noise schedule and sparse budget per step as JSON without opening model files or a Metal device. DiT kernel-option compatibility is checked before generation. Model files, VAE constraints and device availability are checked at execution. It is not a quality prediction.

`inspect-latent INPUT.f32 WIDTH HEIGHT` reports latent RMS and horizontal/vertical neighboring structure without loading models or Metal. Generation reports the same structure for every denoising step. These metrics diagnose structure loss, not visual quality.

## Architecture and verification

The CLI orchestrates three native inference processes. `gpu.rs` owns Metal command submission and kernels; `model.rs` owns transformer weights and `workspace.rs` owns block execution and temporary buffers; `config.rs` validates the typed generation settings and computes the grid schedule; `backend_config.rs` owns kernel options; `denoise.rs` runs the sampling loop and `denoise_step.rs` executes one grid of DiT kernels and the sampler update; `geometry.rs` contains positions and noise; `pipeline.rs` owns the prompt-to-PNG orchestration; `text.rs` and `vae.rs` implement the text encoder and decoder. `benchmarks.rs` and `tests.rs` keep diagnostics outside the CLI and model implementation.

```sh
cargo test --release --locked
```

## Scope

See [benchmarks](../benchmarks/README.md) for measured values and reproducible settings. Reference-image adapters are not implemented. VFX `finish` is a separate RGB post-process.

## Attribution and model terms

See [NOTICES.md](../NOTICES.md). Model weights are not included or relicensed. Read the [Anima model license](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md). Project source is distributed under the [MIT License](../LICENSE).
