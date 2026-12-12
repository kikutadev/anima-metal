use super::*;

pub(crate) const HELP: &str = "anima-metal — independent Rust / Metal inference for Anima

USAGE
  anima-metal generate QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER PROMPT_FILE WIDTH HEIGHT STEPS SEED OUTPUT.png [OPTIONS]
  anima-metal generate-batch QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER PROMPT_FILE WIDTH HEIGHT STEPS SEEDS_CSV OUTPUT_DIRECTORY [OPTIONS]
  anima-metal plan WIDTH HEIGHT STEPS [DiT OPTIONS]\n  anima-metal inspect-latent INPUT.f32 WIDTH HEIGHT\n  anima-metal encode QWEN DIT QWEN_TOKENIZER T5_TOKENIZER PROMPT_FILE OUTPUT.bf16 [--lora=FILE --lora-scale=N]
  anima-metal denoise DIT CONTEXT WIDTH HEIGHT STEPS SEED OUTPUT.f32 [NOISE.f32] [OPTIONS]
  anima-metal decode VAE LATENT WIDTH HEIGHT OUTPUT.png
  anima-metal decode-batch VAE LATENTS_F32 WIDTH HEIGHT COUNT RGB_F32
  anima-metal predict-server DIT [--lora=FILE --lora-scale=N]
  anima-metal adapt-context DIT SOURCE_F32 TOKENS_JSON OUTPUT_CONTEXT
  anima-metal adapt-context-bf16 DIT SOURCE_BF16 TOKENS_JSON OUTPUT_CONTEXT [--lora=FILE --lora-scale=N]
  anima-metal sparse-exec-bench
  anima-metal qkv-bench DIT
  anima-metal gemm-bench DIT
  anima-metal fusion-bench DIT
  anima-metal load-bench DIT
  anima-metal quant-bench DIT
  anima-metal quant-projection-bench DIT
  anima-metal pipeline-bench
  anima-metal combined-bench DIT
  anima-metal tile-bench DIT
  anima-metal mlp-tile-bench DIT
  anima-metal exact-attention-bench
  anima-metal direct-attention-bench
  anima-metal attention-scale-bench
  anima-metal mixed-attention-bench
  anima-metal finish INPUT.png SCENE.json OUTPUT.png
  anima-metal latent-crop INPUT.f32 W H X Y CROP_W CROP_H OUTPUT.f32
  anima-metal patch-rgb BASE.png PATCH.png X Y LOCAL_X LOCAL_Y W H FADE OUTPUT.png
  anima-metal pool-bench
  anima-metal bake-lora BASE LORA SCALE OUTPUT.safetensors
  anima-metal inspect-lora DIT LORA SCALE
  anima-metal lora-bench DIT LORA
  anima-metal vae-attention-bench

OPTIONS (generate / generate-batch / denoise)
  --mlp-bits=16|8|4   Dense (default), INT8, or selective INT4 MLP
  --mlp-rows=N        0 = full (default); otherwise multiple of 64, up to 16384
  --block-chunk=N     Blocks per GPU command buffer (1–28, default 2)
  --fused-gelu       Experimental exact-rounding fused dense MLP
  --half-pv          Experimental mixed-precision self-attention
  --fused-residual   Experimental fused dense output projection
  --direct-attention Write attention output directly in token order
  --shape-quant      Experimental shape-specific packed loads
  --reuse-encoder    Reuse compute encoder within DiT command buffers
  --direct-v         Write value projection directly in head order
  --preset=exact     Experimental combined exact-rounding path
  --preset=mixed     Same fusions, FP16 PV inputs and FP32 accumulation
  --preset=pooled    Experimental spatial 2x2 K/V pooling
  --final-hybrid-every=2 --final-hybrid-radius=1  Experimental final-step local4 attention
  --pool-local=4   Preserve nearby full-width rows in pooled attention
  --pool-every=2 --pool-start=0 --pool-steps=3  Middle-block interval, zero-based start and count
  --attention-group8 Use 64-query shared tiles for direct self-attention
  --wide-attention   128-bit K/V loads for 64-query direct self-attention
  --sampler=euler|er_sde  Native Euler or stochastic ER-SDE
  --final-mlp-compact   Compact both MLP matrices using preceding-step activation energy
  --final-mlp-sort    Calibrate channel order from previous step
  --final-mlp-energy=0.02  Experimental final-step MLP activation energy budget
  --final-mlp-similarity=0.95  Merge only similar MLP inputs outside final ROI
  --final-roi=x0,y0,x1,y1  Protect normalized rectangle in final-step merge
  --final-merge-blocks=N  Compress outside ROI for N centered blocks (default 12)
  --final-sparse-spatial  Spatial 8x8 tile order for final-step sparse attention
  --final-sparse-edge-budget=0.02  Budget for first/last four DiT blocks
  --full-sparse-steps=2  Use final sparse/hybrid attention on last N full-resolution steps
  --final-sparse-budget=0.02  Experimental coarse block screening
  --final-sparse-cohesion=0.5  Keep low-cohesion query/key blocks dense
  --final-pv-budget=0.005  Bound omitted attention value mass in final step
  --final-half-pv     FP16 probability operands only in final self-attention step
  --rope-reference=1536  Experimental image position scaling above reference area (0 disables)
  --rope-spectral       Restore short-range frequencies as noise falls (requires rope reference)
  --refine-anchor=0.35  Whole-frame final low-frequency anchor, 2x refinement only
  --refine-latent=FILE --refine-source=2048x2048 --refine-strength=0.2  Low-noise latent refinement
  --progressive-low-ratio=3/8|1/4  Smaller initial grid (requires mid 5/8)
  --progressive-mid   Insert one 3/4-resolution step between half and full
  --progressive-mid-ratio=5/8  Use a smaller intermediate grid (requires --progressive-mid)
  --progressive-low-steps=N  Half resolution for first N steps, experimental
  --profile-dit       Separate first-step GPU timings for self/cross/MLP
  --mid-sparse-budget=0.02  Optional middle-resolution step sparse attention
  --profile-self      With --profile-final-dit, split self-attention timings
  --profile-final-dit  Separate final-step GPU timings for self/cross/MLP
  --qkv-tile=32       Self QKV tile (0=reference,32/64=fused,128=direct large)
  --lora=FILE --lora-scale=1  Fold DiT block LoRA at load; repeat for multiple adapters
  --cfg=1               Standard CFG; >1 requires negative prompt/context (two DiT passes)
  --negative-prompt=FILE  Negative prompt for CFG>1, otherwise experimental NAG
  --nag-context=FILE     Pre-encoded negative context (denoise only)
  --nag-scale=3 --nag-tau=2.5 --nag-alpha=0.5 --nag-steps=100
  --mlp-wide         Use 64x128 fused dense MLP tiles (with large tiles)
  --large-tiles      Use 128x64 dense MLP tiles for >=4096 token rows
  --vae-queries=16|24|32|48|64  Experimental VAE attention tile
  --keep-latent       Keep latent(s) and report even if VAE fails
  --attention-head-chunk=4 Split wide self-attention into bounded GPU commands
  --vae-query-chunk=8192 Bound each VAE GPU command (full K/V context)
  --vae-strip-rows=128  Exact VAE residual stripe workspace (requires reuse)
  --vae-local-cells=0|1|2  Exact nearby cells with pool8 (optional)
  --vae-pool-kv=2|4|8  Approximate VAE global attention using spatial mean K/V (packed)
  --vae-half-pv      Experimental mixed PV in VAE only (packed, 32 queries)
  --vae-shared-tile  Reuse one on-chip K/V tile (packed, 32 queries)
  --vae-packed-kv    Read Q/K/V directly from projection (requires 24, 32 or 48 queries)
  --vae-reuse        Reuse residual and exclusive norm buffers (implies fast VAE)
  --fast-vae         Experimental vectorized VAE / fused residual (generate or decode)
  --help             Show usage
  --version          Show version

Model files are supplied separately. Tested: Anima Turbo v1.2, Apple M1 Max.
";
pub(crate) fn run() -> Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    if args.len() == 1 || args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    if args.len() == 2 && args[1] == "--version" {
        println!("anima-metal {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    if let Some(i) = args.iter().position(|x| x == "--keep-latent") {
        ensure!(
            matches!(
                args.get(1).map(String::as_str),
                Some("generate" | "generate-batch")
            ),
            "--keep-latent requires generate or generate-batch"
        );
        args.remove(i);
        std::env::set_var("ANIMA_KEEP_LATENT", "1");
    }
    if matches!(
        args.get(1).map(String::as_str),
        Some("generate" | "generate-batch" | "decode" | "decode-batch")
    ) {
        if let Some(i) = args.iter().position(|x| x.starts_with("--vae-queries=")) {
            let flag = args.remove(i);
            let value = flag.strip_prefix("--vae-queries=").unwrap();
            ensure!(
                matches!(value, "16" | "24" | "32" | "48" | "64"),
                "VAE queries must be 16, 24, 32, 48 or 64"
            );
            std::env::set_var("ANIMA_VAE_QUERIES", value);
        }
        if let Some(i) = args
            .iter()
            .position(|x| x.starts_with("--vae-query-chunk="))
        {
            let flag = args.remove(i);
            let n: usize = flag.strip_prefix("--vae-query-chunk=").unwrap().parse()?;
            ensure!(
                n == 0 || (n >= 64 && n <= 65536 && n % 64 == 0),
                "invalid VAE query chunk"
            );
            std::env::set_var("ANIMA_VAE_QUERY_CHUNK", n.to_string());
        }
        if let Some(i) = args.iter().position(|x| x.starts_with("--vae-strip-rows=")) {
            let flag = args.remove(i);
            let n = flag
                .strip_prefix("--vae-strip-rows=")
                .unwrap()
                .parse::<usize>()?;
            ensure!(
                n >= 32 && n <= 1024 && n % 32 == 0,
                "VAE stripe rows must be 32..1024, multiple of 32"
            );
            std::env::set_var("ANIMA_VAE_STRIP_ROWS", n.to_string());
        }
        if let Some(i) = args.iter().position(|x| x == "--vae-pool-kv") {
            args.remove(i);
            std::env::set_var("ANIMA_VAE_POOL_KV", "2");
        }
        if let Some(i) = args.iter().position(|x| x.starts_with("--vae-pool-kv=")) {
            let flag = args.remove(i);
            let value = flag.strip_prefix("--vae-pool-kv=").unwrap();
            ensure!(
                matches!(value, "2" | "4" | "8"),
                "VAE KV pool factor must be 2, 4 or 8"
            );
            std::env::set_var("ANIMA_VAE_POOL_KV", value);
        }
        if let Some(i) = args
            .iter()
            .position(|x| x.starts_with("--vae-local-cells="))
        {
            let flag = args.remove(i);
            let value = flag.strip_prefix("--vae-local-cells=").unwrap();
            ensure!(
                matches!(value, "0" | "1" | "2"),
                "VAE local cells must be 0, 1 or 2"
            );
            std::env::set_var("ANIMA_VAE_LOCAL_CELLS", value);
        }
        if let Some(i) = args.iter().position(|x| x == "--vae-half-pv") {
            args.remove(i);
            std::env::set_var("ANIMA_VAE_HALF_PV", "1");
            std::env::set_var("ANIMA_VAE_PACKED_KV", "1");
        }
        if let Some(i) = args.iter().position(|x| x == "--vae-shared-tile") {
            args.remove(i);
            std::env::set_var("ANIMA_VAE_SHARED_TILE", "1");
            std::env::set_var("ANIMA_VAE_PACKED_KV", "1");
        }
        if let Some(i) = args.iter().position(|x| x == "--vae-packed-kv") {
            args.remove(i);
            std::env::set_var("ANIMA_VAE_PACKED_KV", "1");
        }
        if let Some(i) = args.iter().position(|x| x == "--vae-reuse") {
            args.remove(i);
            std::env::set_var("ANIMA_VAE_REUSE", "1");
            std::env::set_var("ANIMA_FAST_VAE", "1");
        }
        if let Some(i) = args.iter().position(|x| x == "--fast-vae") {
            args.remove(i);
            std::env::set_var("ANIMA_FAST_VAE", "1");
        }
    }
    if matches!(
        args.get(1).map(String::as_str),
        Some(
            "generate"
                | "generate-batch"
                | "encode"
                | "denoise"
                | "denoise-batch"
                | "plan"
                | "predict-server"
                | "adapt-context"
                | "adapt-context-bf16"
        )
    ) {
        let mut adapters: Vec<(String, Option<f32>)> = Vec::new();
        let mut i = 2;
        while i < args.len() {
            if let Some(path) = args[i].strip_prefix("--lora=") {
                ensure!(!path.is_empty(), "empty LoRA path");
                adapters.push((path.to_owned(), None));
                args.remove(i);
            } else if let Some(scale) = args[i].strip_prefix("--lora-scale=") {
                let (_, slot) = adapters
                    .last_mut()
                    .context("LoRA scale requires preceding --lora")?;
                ensure!(slot.is_none(), "duplicate LoRA scale");
                let scale: f32 = scale.parse()?;
                ensure!(scale.is_finite() && scale.abs() <= 4., "invalid LoRA scale");
                *slot = Some(scale);
                args.remove(i);
            } else {
                i += 1;
            }
        }
        if !adapters.is_empty() {
            let adapters: Vec<_> = adapters
                .into_iter()
                .map(|(p, s)| (p, s.unwrap_or(1.)))
                .collect();
            std::env::set_var("ANIMA_LORAS", serde_json::to_string(&adapters)?);
        }
    }
    if matches!(
        args.get(1).map(String::as_str),
        Some("generate" | "denoise" | "generate-batch" | "denoise-batch" | "plan")
    ) {
        for (flag, var) in [
            ("--rope-spectral", "ANIMA_ROPE_SPECTRAL"),
            ("--profile-dit", "ANIMA_PROFILE_DIT"),
            ("--quant-adaptive", "ANIMA_QUANT_ADAPTIVE"),
            ("--profile-final-dit", "ANIMA_PROFILE_FINAL_DIT"),
            ("--profile-self", "ANIMA_PROFILE_SELF"),
            ("--progressive-mid", "ANIMA_PROGRESSIVE_MID"),
            ("--final-half-pv", "ANIMA_FINAL_HALF_PV"),
            ("--final-sparse-spatial", "ANIMA_FINAL_SPARSE_SPATIAL"),
            ("--final-mlp-sort", "ANIMA_FINAL_MLP_SORT"),
            ("--final-mlp-compact", "ANIMA_FINAL_MLP_COMPACT"),
        ] {
            if let Some(i) = args.iter().position(|x| x == flag) {
                args.remove(i);
                std::env::set_var(var, "1");
            }
        }
        for (prefix, var) in [
            ("--rope-reference=", "ANIMA_ROPE_REFERENCE"),
            ("--refine-latent=", "ANIMA_REFINE_LATENT"),
            ("--refine-source=", "ANIMA_REFINE_SOURCE"),
            ("--refine-anchor=", "ANIMA_REFINE_ANCHOR"),
            ("--refine-strength=", "ANIMA_REFINE_STRENGTH"),
            ("--progressive-low-steps=", "ANIMA_PROGRESSIVE_LOW_STEPS"),
            ("--final-roi=", "ANIMA_FINAL_ROI"),
            ("--final-mlp-similarity=", "ANIMA_FINAL_MLP_SIMILARITY"),
            ("--final-mlp-energy=", "ANIMA_FINAL_MLP_ENERGY"),
            ("--qkv-tile=", "ANIMA_QKV_TILE"),
            ("--mid-sparse-budget=", "ANIMA_MID_SPARSE_BUDGET"),
            ("--final-merge-blocks=", "ANIMA_FINAL_MERGE_BLOCKS"),
            ("--progressive-mid-ratio=", "ANIMA_PROGRESSIVE_MID_RATIO"),
            ("--final-pv-budget=", "ANIMA_FINAL_PV_BUDGET"),
            ("--full-sparse-steps=", "ANIMA_FULL_SPARSE_STEPS"),
            ("--final-sparse-budget=", "ANIMA_FINAL_SPARSE_BUDGET"),
            ("--final-sparse-cohesion=", "ANIMA_FINAL_SPARSE_COHESION"),
            (
                "--final-sparse-edge-budget=",
                "ANIMA_FINAL_SPARSE_EDGE_BUDGET",
            ),
            ("--progressive-low-ratio=", "ANIMA_PROGRESSIVE_LOW_RATIO"),
            ("--attention-head-chunk=", "ANIMA_ATTENTION_HEAD_CHUNK"),
            ("--sampler=", "ANIMA_SAMPLER"),
            ("--cfg=", "ANIMA_CFG"),
            ("--final-hybrid-every=", "ANIMA_FINAL_HYBRID_EVERY"),
            ("--final-hybrid-radius=", "ANIMA_FINAL_HYBRID_RADIUS"),
            ("--pool-every=", "ANIMA_POOL_EVERY"),
            ("--pool-steps=", "ANIMA_POOL_STEPS"),
            ("--pool-start=", "ANIMA_POOL_START"),
            ("--pool-local=", "ANIMA_POOL_LOCAL"),
            ("--negative-prompt=", "ANIMA_NEG_PROMPT"),
            ("--nag-context=", "ANIMA_NEG_CONTEXT"),
            ("--nag-scale=", "ANIMA_NAG_SCALE"),
            ("--nag-tau=", "ANIMA_NAG_TAU"),
            ("--nag-alpha=", "ANIMA_NAG_ALPHA"),
            ("--nag-steps=", "ANIMA_NAG_STEPS"),
        ] {
            if let Some(i) = args.iter().position(|x| x.starts_with(prefix)) {
                let flag = args.remove(i);
                let value = flag.strip_prefix(prefix).unwrap();
                ensure!(!value.is_empty(), "missing {prefix} value");
                if prefix == "--negative-prompt=" {
                    ensure!(
                        matches!(args[1].as_str(), "generate" | "generate-batch"),
                        "negative prompt requires generate"
                    );
                }
                if prefix == "--nag-context=" {
                    ensure!(
                        matches!(args[1].as_str(), "denoise" | "denoise-batch"),
                        "negative context requires denoise"
                    );
                }
                std::env::set_var(var, value);
            }
        }
        ensure!(
            matches!(
                std::env::var("ANIMA_SAMPLER").as_deref().unwrap_or("euler"),
                "euler" | "er_sde"
            ),
            "sampler must be euler or er_sde"
        );
        NagSettings::from_env()?;
        if let Some(i) = args.iter().position(|x| x.starts_with("--preset=")) {
            let flag = args.remove(i);
            ensure!(
                matches!(
                    flag.as_str(),
                    "--preset=exact" | "--preset=mixed" | "--preset=pooled"
                ),
                "unknown preset"
            );
            if flag != "--preset=mixed" {
                ensure!(
                    !args.iter().any(|a| a == "--half-pv")
                        && std::env::var("ANIMA_HALF_PV").as_deref() != Ok("1"),
                    "exact/pooled requires FP32 attention aggregation"
                );
                if flag == "--preset=exact" {
                    ensure!(
                        std::env::var("ANIMA_POOL_EVERY").as_deref().unwrap_or("0") == "0",
                        "exact cannot use pooling"
                    );
                } else if std::env::var_os("ANIMA_POOL_EVERY").is_none() {
                    std::env::set_var("ANIMA_POOL_EVERY", "2");
                }
            } else {
                ensure!(
                    !args
                        .iter()
                        .any(|a| a.starts_with("--mlp-bits=") && a != "--mlp-bits=16")
                        && std::env::var("ANIMA_MLP_BITS").as_deref().unwrap_or("16") == "16",
                    "--preset=mixed requires dense 16-bit weights"
                );
                std::env::set_var("ANIMA_HALF_PV", "1");
            }
            for var in [
                "ANIMA_FUSED_GELU",
                "ANIMA_FUSED_RESIDUAL",
                "ANIMA_DIRECT_ATTN",
                "ANIMA_FAST_VAE",
                "ANIMA_REUSE_ENCODER",
                "ANIMA_DIRECT_V",
                "ANIMA_ATTN_GROUP8",
                "ANIMA_WIDE_ATTN",
                "ANIMA_LARGE_TILES",
            ] {
                std::env::set_var(var, "1");
            }
        }
        for (flag, var) in [
            ("--reuse-encoder", "ANIMA_REUSE_ENCODER"),
            ("--direct-v", "ANIMA_DIRECT_V"),
            ("--attention-group8", "ANIMA_ATTN_GROUP8"),
            ("--wide-attention", "ANIMA_WIDE_ATTN"),
            ("--large-tiles", "ANIMA_LARGE_TILES"),
            ("--mlp-wide", "ANIMA_MLP_WIDE"),
        ] {
            if let Some(i) = args.iter().position(|x| x == flag) {
                args.remove(i);
                std::env::set_var(var, "1");
            }
        }
        if let Some(i) = args.iter().position(|x| x.starts_with("--mlp-rows=")) {
            let flag = args.remove(i);
            let n = flag.strip_prefix("--mlp-rows=").unwrap().parse::<usize>()?;
            ensure!(
                n == 0 || (n >= 64 && n % 64 == 0 && n <= 16384),
                "MLP rows must be 0 or a multiple of 64 (64–16384)"
            );
            std::env::set_var("ANIMA_MLP_ROWS", n.to_string());
        }
        if let Some(i) = args.iter().position(|x| x.starts_with("--block-chunk=")) {
            let flag = args.remove(i);
            let n = flag
                .strip_prefix("--block-chunk=")
                .unwrap()
                .parse::<usize>()?;
            ensure!((1..=28).contains(&n), "block chunk must be 1..28");
            std::env::set_var("ANIMA_BLOCK_CHUNK", n.to_string());
        }
        for (flag, var) in [
            ("--fused-residual", "ANIMA_FUSED_RESIDUAL"),
            ("--direct-attention", "ANIMA_DIRECT_ATTN"),
            ("--shape-quant", "ANIMA_SHAPE_QUANT"),
        ] {
            if let Some(i) = args.iter().position(|x| x == flag) {
                args.remove(i);
                std::env::set_var(var, "1");
            }
        }
        if let Some(i) = args.iter().position(|x| x == "--half-pv") {
            args.remove(i);
            std::env::set_var("ANIMA_HALF_PV", "1");
        }
        if let Some(i) = args.iter().position(|x| x == "--fused-gelu") {
            args.remove(i);
            std::env::set_var("ANIMA_FUSED_GELU", "1");
        }
        if let Some(i) = args.iter().position(|x| x.starts_with("--mlp-bits=")) {
            let flag = args.remove(i);
            let bits = flag.strip_prefix("--mlp-bits=").unwrap();
            ensure!(
                matches!(bits, "4" | "8" | "16"),
                "--mlp-bits must be 4, 8 or 16"
            );
            std::env::set_var("ANIMA_MLP_BITS", bits);
        }
    }
    if args.get(1).map(String::as_str) == Some("adapt-context") {
        return text::adapt_context(&args[2..], false);
    }
    if args.get(1).map(String::as_str) == Some("adapt-context-bf16") {
        return text::adapt_context(&args[2..], true);
    }
    if args.get(1).map(String::as_str) == Some("predict-server") {
        return predictor::run(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("bake-lora") {
        return lora::bake(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("inspect-lora") {
        return lora::inspect(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("lora-bench") {
        return lora::bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("vae-attention-bench") {
        return vae_attention_bench();
    }
    if args.get(1).map(String::as_str) == Some("finish") {
        return vfx::finish(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("mlp-register-bench") {
        return mlp_tile_bench(&args[2..], true);
    }
    if args.get(1).map(String::as_str) == Some("mlp-tile-bench") {
        return mlp_tile_bench(&args[2..], false);
    }
    if args.get(1).map(String::as_str) == Some("sparse-exec-bench") {
        return sparse_exec_bench();
    }
    if args.get(1).map(String::as_str) == Some("pool-bench") {
        return pool_bench();
    }
    if args.get(1).map(String::as_str) == Some("mixed-attention-bench") {
        return attention_scale_bench(true, false, false, false);
    }
    if args.get(1).map(String::as_str) == Some("transpose-attention-bench") {
        return attention_scale_bench(false, false, false, true);
    }
    if args.get(1).map(String::as_str) == Some("exact-attention-bench") {
        return attention_scale_bench(false, false, true, false);
    }
    if args.get(1).map(String::as_str) == Some("direct-attention-bench") {
        return attention_scale_bench(false, true, false, false);
    }
    if args.get(1).map(String::as_str) == Some("attention-scale-bench") {
        return attention_scale_bench(false, false, false, false);
    }
    if args.get(1).map(String::as_str) == Some("tile-bench") {
        return tile_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("combined-bench") {
        return combined_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("pipeline-bench") {
        return pipeline_bench();
    }
    if args.get(1).map(String::as_str) == Some("quant-projection-bench") {
        return quant_projection_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("quant-bench") {
        return quant_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("load-bench") {
        return load_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("fusion-bench") {
        return fusion_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("qkv-bench") {
        return qkv_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("gemm-bench") {
        return gemm_bench(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("inspect-latent") {
        return metrics::inspect_latent(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("plan") {
        return config::plan(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("generate-batch") {
        return generate_batch(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("denoise-batch") {
        return denoise(&args[2..], true);
    }
    if args.get(1).map(String::as_str) == Some("generate") {
        return generate(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("encode") {
        return text::encode(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("anchor-latent") {
        return anchor::run(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("latent-crop") {
        return region::latent_crop(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("patch-rgb") {
        return region::patch_rgb(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("decode-batch") {
        return vae::decode_batch(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("decode") {
        return vae::decode(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("denoise") {
        return denoise(&args[2..], false);
    }
    ensure!(
        args.get(1).map(String::as_str) == Some("reference-block-bench") && args.len() == 4,
        "unknown command; use --help"
    );
    reference_block_bench(&args[2..])
}
