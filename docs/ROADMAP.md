# Roadmap

## Native LoRA stack acceptance

Python unit suite: 10 passed, including invalid alpha, canonical alias mismatch, dropped second adapter and unchanged zero-strength stack. Real standard loader: Highres Aesthetic Boost 896, Turbo 4step v3 1092, Turbo v0.2 1016 tensors exact; zero, invalid input and cleanup passed.

Validate scalar finite alpha and canonical alias identity before Comfy conversion. Require exactly one new attachment for each nonzero load and no new attachment at zero strength. Reject a missing second adapter even when its target set matches an existing adapter. Verify isolated regression tests and real adapters.

## Current pass: native LoRA folding and validation

Single and stacked adapters now use the same checked dispatch; Metal checks the actual BF16 or FP16 stored bits in all three merge kernels. Overflow, nonfinite inputs, and finite reference results verified. 55 Rust tests passed. Real compact text adapter and six standard/native graphs queued; no new full-model parity claim yet. Stock is read-only; all new images remain local.

## Current pass: reuse stock CLIP contexts across sampling sessions

Keep at most two CPU context entries for identical model and adapter identities. Invalidate on tracked mutations; untrackable inference-mode factors are cached only within a session. Six actual Comfy graphs and seven images matched prior RGB exactly; repeated base-to-batch sampling recorded two context cache hits instead of zero. Seven Python tests passed. Discard trial streaming serialization because measured RSS was essentially unchanged; retain upstream safetensors and correct storage alias tracking. Stock read-only; generated validation images remain private.

## Current pass: normal checkout and Turbo baseline qualification

Run the actual Comfy server against the repository root entrypoint. Compare Turbo 4step to the same scene with a normal full-step recipe rather than the underconverged four-step control alone. Completed: real repository-root registration and 768×1024 Base v1.0 24-step Euler/simple CFG 4.5 graph; same prompt/seed as the four-step Turbo v3 ER-SDE CFG 1 recipe. The normal graph completed in 109.07 s and earlier Turbo graph in 12.44 s, but runs were not controlled timing pairs. Turbo better resolved scene/clothing on this one prompt; normal retained a softer expression. Add ordinary LoraLoaderModelOnly + native VAE four-step UI/API example, ten links checked. Original-image evaluation remains local, without Stock writes.

## Current pass: compact stock CLIP adapter input and immutable source identity

The Python stock CLIP bridge already converts hidden states to BF16 before caching. Transfer those words without expanding to F32 on disk; expand exactly once into shared Metal storage, preserving original FP32 diagnostic input. Bind cached native conditioning and MODEL use to the actual loaded checkpoint, executable and custom adapter file identities. Implemented direct BF16 transport with exact expansion of every finite BF16 bit pattern, 54 Rust tests, 7 Python client tests and actual Comfy loader/mock-child checks. Actual compact/wide text adapter output matched all 1,048,576 bytes at scales 0 and 0.65; six real Comfy graphs (seven images) matched prior RGB exactly. No speed claim.

## Current pass: interruptible predictor transport

Use nonblocking input/output pipes and retry transient EAGAIN, preserving interruption checks and child cleanup. Real 8 MiB stalled-pipe interruption, child reaping and session reset passed. Actual Turbo 4step v3 768×1024 four-step CFG 1 ER-SDE art comparison with standard LoRA, stock CLIP and native VAE completed. The four-step base is visibly underconverged; the Turbo output is a resolved illustration. This is not a comparison against a full-step baseline. Artwork remains local.

## Current pass: direct ComfyUI checkout installation

Make a normal repository clone under custom_nodes discoverable without manual symlinks. Keep the standalone Rust build and existing package entrypoint. Verified direct root loading with actual ComfyUI 0.37.0: all 5 custom nodes registered and input/output schemas inspected. All three repositories loaded in the same process. Existing package symlink installation remains available.

## Current pass: native VAE socket and bounded decode batches

Use the native Anima decoder behind ordinary ComfyUI VAEDecode, accepting the unnormalized single-frame Wan21 latent directly and returning unclipped-to-8-bit IMAGE floats (clamped to [0,1]). Keep standalone normalized-latent PNG behavior unchanged. Share layer preparation across bounded groups of independent images, test exact per-image equivalence, validate inputs before GPU work, and supply an editor/API workflow. Implemented native decode-batch, shared stage preparation, direct RGB F32 transport, socket/workflow and preflight. CPU standard VAEDecode bridge, seven client tests and Rust unit tests passed. Real 384×512 two-image VAE batch matches separate raw RGB floats and previous normalized PNG exactly; weight preparation calls 208→104, batch decode 0.783 s (one observation). Six actual ER-SDE ComfyUI graphs with native VAE and two real LoRAs passed, including batch/single and standard/custom loader RGB equality.

## Current pass: geometry-scoped predictor and exact KV storage

Keep spatial workspaces resident across different CFG token lengths, growing only token-dependent projection buffers as needed. Avoid the redundant full-length KV compaction when there is no padding; borrow existing scratch for padded contexts, preserving suffix validation. Compare varied context lengths, padded and unpadded inputs, and actual standard sampler output with the prior build.

Completed: seven real old/new predictions bit-exact across token lengths 32/96 (39 active)/64 and two spatial geometries; full workspace rebuilds 7→2 with one token scratch growth. Six actual ER-SDE ComfyUI graphs with Highres Boost and Turbo v0.2 reproduced all seven prior RGB outputs. 52 Rust tests passed. No controlled wall-time claim.

## Current pass: directly pack LoRA factors into Metal storage

Avoid allocating per-factor conversion vectors and joined rank copies at load time. Fill shared F32 Metal buffers directly in the same rank order and scale arithmetic as the existing fold. Preserve the distinction between single-adapter scaling and concatenated multi-adapter rounding. Compare old/new real DiT predictions with active mixed adapters and test mixed dtypes/negative scales. Completed: BF16/F16/F32 factor conversion and offset/negative-scale tests, 52 Rust tests. Real active Highres Boost 0.35 + Turbo v0.2 -0.25 128×128 DiT predictions match exactly over four old/new/new/old runs. First prediction 10.503/1.592/1.519/1.672 s; first cold baseline is anomalous, no performance multiplier claimed.

## Current pass: exact two-context wire reuse

Apply P-Image wire reduction to Anima's alternating CFG contexts. Reference either of the two existing MRU context entries, bounded by the current predictor session and exact BF16 bytes; reject absent or mismatched references. Compare real full-frame and abbreviated predictions across eviction and geometry changes, then qualify standard KSampler. Completed: 7 real full/reference predictions exactly match, including geometry and eviction; 229,376 bytes omitted and absent slot rejected. Six actual ER-SDE standard/custom/zero/active/batch graphs with two adapters produced all seven RGB outputs identical to the previous build. Base graph omitted 2,097,152 context bytes and batch graph omitted 6,291,456 bytes. Rust 51 tests, child transport and CLIP cache CPU checks passed. No matched-load wall-time claim.

## Current pass: normalize adapter export and stock CLIP conditioning

Normalize ordinary factor aliases before standard Comfy loading and reduce export copies without sharing mutable tensors. Check actual adapters and co-installed node packages. Cache repeated exact stock CLIP adaptation only for the sampling session, tied to the active LoRA stack; verify change of input and cleanup. Qualify actual standard KSampler after the protocol refactor.

Completed canonical factor normalization and exact accepted target coverage, selective copying during export, and two-entry byte-exact stock CLIP adaptation cache scoped to one sampling session. All three installed ordinary adapters (3,004 tensors), seven client tests and cache tests passed; all six hook orders passed optional co-installed integration. Cache tests cover input changes, eviction, adapter scope and result mutation using a fake adapter. Real current-build standard KSampler qualification: six Base v1.0 256×256 ER-SDE graphs with Highres/Aesthetic Boost + Turbo v0.2 passed, active standard/custom RGB exact and zero matches base. Stock CLIP/standard VAE Aesthetic v1.1 768×1024 24-step base and Boost 0.35 passed; private outputs inspected. Rust KV cache reports 46/48 hits on the base portrait, but Python CLIP adaptation cache reported zero hits on both portrait graphs (conditioning adapted only once per input); no speed claim for that cache. QA GET timeouts now retry without resubmitting.

## Current pass: strict native sampler boundaries

Apply Illustrious's typed, bounded predictor framing and P-Image's complete standard LoRA preflight to Anima. Reject duplicate, orphan and unknown adapter targets rather than silently applying subsets, preserving valid adapter factors and clone-local semantics. Check all locally installed real adapter files through the standard loader; keep stock Comfy models unaffected. Reuse the independent Metal runtime and keep artwork private until explicitly owner-liked.

Completed: typed bounded request framing rejects unknown and duplicate fields, truncated bodies and invalid values. Real standard Comfy loader checks on Base v1.0: Highres/Aesthetic Boost 448 targets, Turbo v0.2 508, Turbo 4step v3 364; all 3,004 factor tensors exact through export, including clone isolation, zero scale and unknown/orphan rejection. 51 Rust tests passed. This is structural qualification, not a new full-image quality claim.

## Current pass: native MODEL and Comfy sampler

Expose the shared DiT prediction path via a bounded resident binary protocol, with reusable workspace and exact context KV cache. Provide a weightless Comfy MODEL, native CONDITIONING and ordinary KSampler/VAEDecode workflow; validate real adapter zero/active identity and stock flow comparison. Keep unsupported controls/patches explicit. Preserve standalone generation and private artwork.

Completed: resident native predictor and bounded two-entry context KV cache; standard Comfy MODEL with scoped process lifetime; shared native LLM adapter for native and stock CLIP conditioning; clone-local standard LoRA patch conversion; API and editor workflows. Matched one-step Euler latents were exactly equal on three real-model cases with two real adapters. Six KSampler Euler graphs (custom and standard LoRA) and five ER-SDE/stock CLIP graphs (including stock CPU MODEL reference) passed; active standard/custom LoRA RGB outputs matched. Six additional ER-SDE graphs with stock CLIP plus standard/custom LoRA passed with no external tokenizer files installed; outputs matched the previous stock-CLIP run. Stock-model RGB MAE was 8.954/255 on one 256×256 two-step image, not proof of aesthetic parity. Aesthetic v1.1 completed two 768×1024 24-step Euler renders (48 native evaluations, 46 context cache hits per graph); one composition did not show a clear quality improvement with the style adapter. Next: broader sampler and controlled kernel/quality qualification.

Ported Illustrious cache invalidation and native session guards: file signatures cover checkpoint, adapters, text encoder, VAE, tokenizer files and executable as relevant; replacing a same-size file with the same mtime still invalidates the signature. The resident transport rejects invalid dimensions, sigma and nonfinite inputs before writing a frame; CPU subprocess round-trip and cleanup are checked. No inference math change.

## Current pass: unified generation lifecycle and real adapters

Unify single/batch generation request validation, conditioning, phase reports and no-clobber output publication. Preserve existing CLI and per-seed results. Verify real ComfyUI graphs with actual DiT and LLM-adapter LoRAs, and compare original artwork with the same prompt/seed. Standard KSampler remains a separate acceptance gate.

- Completed: typed generation request, shared single/batch stage lifecycle and reporting, frozen prompt inputs, preflight negative prompt/CFG/noise validation, child-only negative context, no-clobber output and report publication. 48 Rust and 5 Python tests pass.
- Actual ComfyUI Base v1.0, 256×256, ER-SDE 2 steps, CFG 4.5, seed 42: Turbo LoRA v0.2 + Highres/Aesthetic Boost (both 0 or 0.8), four graphs passed before and after refactor. All five RGB outputs unchanged across revisions; base/first batch/zero hash prefix a5f454e79b9166f9, active a5f2a44a6640d6d66, second seed 0c45b782980e849a. Standard Wan21 LATENT output decodes via ordinary VAELoader/VAEDecode with CPU VAE MAE 0.944/255.
- Full 768×1024, 30-step base/style adapter comparison completed locally; no quality improvement for that composition. No new artwork published. No speed claim.
- Next: native MODEL predictor accepting standard sampler conditioning/sigmas; test against the stock Anima flow and preserve independent CLI.

## ComfyUI integration and adapter refactor

Deliver an installable, independent native generation node with standard Comfy model folders, chainable DiT LoRA selection, cancellation of all child stages, batch IMAGE output and a real API workflow regression. Start with the existing native pipeline; standard MODEL/KSampler integration is a separate gate, not claimed by the generation node. Separate adapter planning from GPU folding, preflight real adapter files without GPU, preserve Anima BF16 rounding and CFG. Compare native outputs with stock ComfyUI on shared inputs where possible. Keep new gallery images private until explicit owner approval.

Native LoRA and standard CFG (2026-12-10): implemented multiple conventional DiT block adapters with independent scales, native GPU load-time folding and two-condition FP32 CFG for fixed-grid dense inference. All 45 Rust tests passed. Real Anima Base v1.0 checkpoint, synthetic rank-2 adapters: 256×256 Euler/2 steps verified zero-scale equality, identical positive/negative CFG equality, and changed latents with distinct negative text and nonzero adapters. Public generate CLI at 1024×1280, ER-SDE/2 steps, CFG 4.5 and two adapters completed PNG generation. Reproduce with scripts/check-lora-render.py. Real style adapters, Aesthetic and full-length high-quality generation remain to be evaluated; no art quality conclusion from the synthetic test.

- Public benchmark baseline: unmodified MFlux CLI, default compute/memory settings, with only the documented quantize option for Q8/Q4. Match checkpoint, prompt, resolution, seed, steps and guidance; repeat in opposite order and report full wall time, peak physical footprint and images. Controlled non-stock MLX results are historical research only.
- Quantized inference: common Exact settings and fused quantized epilogues implemented. Controlled Turbo v1.1 DiT sweep and real-weight projection experiments complete (benchmarks/controlled-precision-v11.json, quant-projection-v11.json). K=64 and projection staging remain experimental; full DiT was slower despite identical outputs. Half-vector unpack, ping-pong tiles and hardware fragment loading were evaluated against identical real-weight inputs with GPU timestamps (benchmarks/quant-kernel-sweep-v11.json); no consistent speedup, so not used in production. Exact BF16→FP16 table conversion implemented; experimental pipelines excluded from normal inference. Stock CLI remeasured across all six configurations (benchmarks/stock-native-v11.json); all outputs pixel-identical to prior runs. Next: use actual native MLP/attention phase timings and arithmetic-intensity analysis to target a stable GPU compute speedup, then repeat balanced stock CLI measurements. Do not tune MLX.
- Maintain one standalone Rust/Metal engine and validate the documented CLI from a clean checkout.
- Prioritize end-to-end comparison against the unmodified MFlux CLI with its default precision and memory settings. Use the same checkpoint (MFlux 0.24.0 defaults to Turbo v1.1), prompt, resolution, steps and guidance; compare elapsed time, peak process physical footprint and output images. Native and MLX seeds use different random streams. 1024×1280 repeated in opposite order; 2048², Q4 and Q8 results and images recorded. Next: repeat the stock CLI comparison after native optimizations; do not tune MFlux. Keep controlled DiT-only measurements separate.
- Controlled comparison with shared noise/context is retained as research evidence only, not the public baseline.
- Research: [native 4K generation](research-4k.md).

2026-12-11: implemented independent Comfy node package, UI/API workflow, CPU client tests and real server registration/model discovery. Native adapter plans cache validated tensor spans and reject key collisions, support PEFT A/B and integer alpha, and split LLM-adapter and DiT coverage by phase. Base v1.0 and Aesthetic v1.1 each passed structural inspection of turbo4 v3 (364), Highres/Aesthetic Boost (448), and Turbo LoRA v0.2 (448 DiT + 60 LLM targets). Subsequent GPU workflow regression and single-scene visual comparison are recorded above; no speedup is claimed from the metadata refactor. Detail Tweaker and Masterpiece downloads returned HTTP 401.

- Final direct-factor regression: six real ComfyUI graphs (base, batch, zero, active, standard zero and standard active) produced seven RGB-exact images against the preceding build.
