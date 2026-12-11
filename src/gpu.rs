use super::*;

// Every possible BF16 bit pattern maps to exactly one half word. Reuse a
// compact table rather than converting billions of checkpoint scalars.
fn convert_bf16_to_fp16(source: &[u8], dest: &mut [u16]) {
    static TABLE: std::sync::OnceLock<Box<[u16]>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|v| f16::from_f32(bf16::from_bits(v).to_f32()).to_bits())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    assert_eq!(source.len(), dest.len() * 2);
    for (v, b) in dest.iter_mut().zip(source.chunks_exact(2)) {
        *v = table[u16::from_le_bytes([b[0], b[1]]) as usize];
    }
}
#[cfg(test)]
mod weight_conversion_tests {
    use super::*;
    #[test]
    fn exact_bf16_checkpoint_conversion() {
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let mut out = vec![0; src.len()];
        convert_bf16_to_fp16(bytes(&src), &mut out);
        assert_eq!(
            out,
            src.iter()
                .map(|&v| f16::from_f32(bf16::from_bits(v).to_f32()).to_bits())
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn checkpoint_conversion_timing() {
        let src: Vec<u16> = (0..16_777_216usize)
            .map(|i| {
                let v = ((i.wrapping_mul(2654435761) >> 16) & 65535) as f32 / 65535.0 - 0.5;
                bf16::from_f32(v * 0.1).to_bits()
            })
            .collect();
        let mut a = vec![0; src.len()];
        let mut b = vec![0; src.len()];
        convert_bf16_to_fp16(bytes(&src), &mut b);
        let mut old = vec![];
        let mut new = vec![];
        for i in 0..8 {
            for j in 0..2 {
                let t = Instant::now();
                if (i + j) % 2 == 0 {
                    for (v, w) in a.iter_mut().zip(src.iter()) {
                        *v = f16::from_f32(bf16::from_bits(*w).to_f32()).to_bits();
                    }
                    old.push(t.elapsed().as_secs_f64() * 1000.);
                } else {
                    convert_bf16_to_fp16(bytes(&src), &mut b);
                    new.push(t.elapsed().as_secs_f64() * 1000.);
                }
                std::hint::black_box((&a, &b));
            }
        }
        assert_eq!(a, b);
        old.sort_by(f64::total_cmp);
        new.sort_by(f64::total_cmp);
        eprintln!(
            "32 MiB conversion, scalar median {:.3} ms, LUT median {:.3} ms; exact",
            old[4], new[4]
        );
    }
}

pub(crate) struct NegativeKv {
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    pub(crate) stored: usize,
    pub(crate) logical: usize,
}
pub(crate) struct NegativeContext {
    pub(crate) buffer: Buffer,
    pub(crate) logical: usize,
    pub(crate) stored: usize,
}
pub(crate) struct SparseScratch {
    pub(crate) qm: Buffer,
    pub(crate) km: Buffer,
    pub(crate) qc: Buffer,
    pub(crate) kc: Buffer,
    pub(crate) mask: Buffer,
    pub(crate) stats: Buffer,
    pub(crate) budget: f32,
    pub(crate) cohesion: f32,
    pub(crate) spatial: Option<(Buffer, Buffer, usize)>,
    pub(crate) edge_budget: f32,
    pub(crate) mid_spatial: Option<(Buffer, Buffer, usize)>,
}
pub(crate) struct MlpSort {
    pub(crate) scores: Buffer,
    pub(crate) order: Buffer,
    pub(crate) up: Buffer,
    pub(crate) down: Buffer,
    pub(crate) compact: bool,
    pub(crate) counts: std::cell::RefCell<[usize; 28]>,
    pub(crate) omitted: std::cell::RefCell<[f32; 28]>,
}
pub(crate) struct MlpSparse {
    pub(crate) energy: Buffer,
    pub(crate) mask: Buffer,
    pub(crate) stats: Buffer,
    pub(crate) budget: f32,
    pub(crate) tile: usize,
    pub(crate) sorted: Option<MlpSort>,
}
pub(crate) struct Gpu {
    pub(crate) d: Device,
    pub(crate) q: metal::CommandQueue,
    pub(crate) p: HashMap<&'static str, ComputePipelineState>,
    pub(crate) half_pv: bool,
    pub(crate) pv_budget: f32,
    pub(crate) pv_stats: Option<Buffer>,
    pub(crate) pv_active: std::cell::Cell<bool>,
    pub(crate) sparse: Option<SparseScratch>,
    pub(crate) sparse_active: std::cell::Cell<bool>,
    pub(crate) sparse_layer_budget: std::cell::Cell<f32>,
    pub(crate) mlp_sparse: Option<MlpSparse>,
    pub(crate) mlp_sparse_active: std::cell::Cell<bool>,
    pub(crate) mlp_calibrate: std::cell::Cell<bool>,
    pub(crate) final_hybrid_every: usize,
    pub(crate) final_hybrid_radius: usize,
    pub(crate) pool_every: usize,
    pub(crate) pool_local: usize,
    pub(crate) pool_active: std::cell::Cell<bool>,
    pub(crate) fuse_gelu: bool,
    pub(crate) fuse_residual: bool,
    pub(crate) direct_attention: bool,
    pub(crate) shape_quant: bool,
    pub(crate) quant_adaptive: bool,
    pub(crate) quant_scratch: std::cell::RefCell<Option<Buffer>>,
    pub(crate) fast_vae: bool,
    pub(crate) vae_reuse: bool,
    pub(crate) vae_packed_kv: bool,
    pub(crate) vae_shared_tile: bool,
    pub(crate) vae_half_pv: bool,
    pub(crate) vae_queries: usize,
    pub(crate) vae_query_chunk: usize,
    pub(crate) attention_head_chunk: usize,
    pub(crate) reuse_encoder: bool,
    pub(crate) direct_v: bool,
    pub(crate) qkv_tile: usize,
    pub(crate) large_tiles: bool,
    pub(crate) mlp_wide: bool,
    pub(crate) mlp_rows: usize,
    pub(crate) attention_groups: usize,
    pub(crate) wide_attention: bool,
    pub(crate) profile_self: bool,
    pub(crate) profile_active: std::cell::Cell<bool>,
    pub(crate) profile_ms: std::cell::RefCell<[f64; 3]>,
    pub(crate) self_profile: std::cell::RefCell<[f64; 4]>,
    pub(crate) nag: NagSettings,
    pub(crate) nag_enabled: bool,
    pub(crate) nag_active: std::cell::Cell<bool>,
    pub(crate) cfg_negative: std::cell::Cell<bool>,
    pub(crate) lora: Option<lora::AdapterSet>,
    pub(crate) encoder: std::cell::RefCell<Option<metal::ComputeCommandEncoder>>,
    pub(crate) dispatch_count: std::cell::Cell<u64>,
    pub(crate) encoder_count: std::cell::Cell<u64>,
    pub(crate) encode_ms: std::cell::Cell<f64>,
    pub(crate) gpu_ms: std::cell::Cell<f64>,
    pub(crate) wait_ms: std::cell::Cell<f64>,
    pub(crate) timed_buffers: std::cell::Cell<u64>,
}
impl Gpu {
    pub(crate) fn new() -> Result<Self> {
        Self::new_for("all")
    }
    pub(crate) fn new_for(stage: &str) -> Result<Self> {
        let options = BackendOptions::from_env()?;
        Self::with_options(stage, options)
    }
    pub(crate) fn with_options(stage: &str, options: BackendOptions) -> Result<Self> {
        let vae_queries = options.vae_queries;
        let d = Device::system_default().context("Metal unavailable")?;
        let q = d.new_command_queue();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let source = if stage == "vfx" {
            include_str!("vfx.metal")
        } else {
            concat!(
                include_str!("attention.metal"),
                "\n",
                include_str!("ops.metal"),
                "\n",
                include_str!("vae.metal"),
                "\n",
                include_str!("text.metal"),
                "\n",
                include_str!("vfx.metal")
            )
        };
        let source = if stage == "all" {
            format!(
                "#define ANIMA_TILE_BENCH_ONLY 1\n#define ANIMA_QUANT_PROJECTION_BENCH 1\n{source}"
            )
        } else if stage == "quant-projection-bench" {
            format!("#define ANIMA_QUANT_PROJECTION_BENCH 1\n{source}")
        } else if stage == "sparse-bench" {
            format!("#define ANIMA_SPARSE_EXEC_BENCH 1\n{source}")
        } else {
            source.to_owned()
        };
        let lib = d
            .new_library_with_source(&source, &opts)
            .map_err(anyhow::Error::msg)?;
        let mut p = HashMap::new();
        for name in [
            "gemm_half",
            "gemm_half_gelu",
            "gemm_half_gelu_reg24",
            "gemm_half_gelu_reg42",
            "gemm_half_gelu_reg22",
            "gemm_half_gelu_reg24_small",
            "gemm_half_gelu_load",
            "gemm_half_gelu_load_large",
            "gemm_half_residual_reg24",
            "gemm_half_residual_reg42",
            "gemm_half_residual_reg22",
            "gemm_half_residual_reg24_small",
            "gemm_half_residual_load",
            "gemm_half_residual_load_large",
            "gemm_half_gelu_k16_22",
            "gemm_half_gelu_k16_42",
            "gemm_half_gelu_k16_24",
            "gemm_half_gelu_k64_22",
            "gemm_half_gelu_k64_42",
            "gemm_half_gelu_k64_24",
            "gemm_half_residual_k16_22",
            "gemm_half_residual_k16_42",
            "gemm_half_residual_k16_24",
            "gemm_half_residual_k64_22",
            "gemm_half_residual_k64_42",
            "gemm_half_residual_k64_24",
            "gemm_half_gelu_large",
            "gemm_half_gelu_wide",
            "gemm_half_residual_wide",
            "gemm_half_residual_large",
            "mlp_tile_energy",
            "mlp_channel_energy",
            "mlp_compact_up",
            "mlp_compact_down",
            "mlp_tile_select",
            "gemm_half_residual_sparse128",
            "gemm_half_residual_sparse64",
            "gemm_half_residual",
            "gemm_half_head_major",
            "gemm_qkv_64",
            "gemm_half_head_large",
            "gemm_qkv_32",
            "qk_norm_inplace",
            "attention_token_major",
            "attention_group2",
            "attention_group8",
            "attention_group8_wide",
            "attention_budget_pv",
            "sparse_summary",
            "sparse_screen",
            "sparse_screen_3k",
            "sparse_screen_4k",
            "attention_sparse_screened",
            "attention_sparse_spatial",
            "attention_sparse_screened_slice",
            "attention_sparse_spatial_slice",
            "attention_sparse_g4",
            "attention_sparse_skip",
            "attention_sparse_g4_skip",
            "attention_sparse_direct",
            "attention_sparse_transpose",
            "attention_sparse_pair",
            "attention_sparse_pair_skip",
            "attention_sparse_matrix",
            "attention_sparse_vector",
            "norm_heads_spatial",
            "gemm_half_head_spatial",
            "attention_transpose_k",
            "attention_swizzle32",
            "attention_swizzle64",
            "attention_region_weighted",
            "region_merge_bf",
            "region_restore_bf",
            "region_mlp_similarity",
            "region_merge_half",
            "attention_direct_load",
            "attention_skip_scale",
            "attention_float_v",
            "attention_group8_wide_half",
            "pool_kv_2x2",
            "pool_kv_4x4",
            "attention_local4_slice",
            "attention_hybrid",
            "attention_group8_head_slice",
            "attention_group16",
            "attention_group16_wide",
            "attention_half_pv_token_major",
            "attention_half_pv",
            "gemm_half_wide32",
            "gemm_tile_32x64",
            "gemm_tile_64x32",
            "gemm_tile_64x128",
            "gemm_tile_128x64",
            "gemm_half_ping32",
            "gemm_half_ping16",
            "gemm_half_wide64",
            "gemm_i8",
            "gemm_i4",
            "gemm_i4_wide",
            "gemm_i8_wide",
            "gemm_i8_gelu",
            "gemm_i8_gelu_large",
            "gemm_i8_residual",
            "gemm_i8_residual_large",
            "gemm_i4_gelu",
            "gemm_i4_gelu_large",
            "gemm_i4_residual",
            "gemm_i4_residual_large",
            "gemm_i8_gelu_k64",
            "gemm_i8_gelu_wide",
            "gemm_i8_residual_k64",
            "gemm_i8_residual_wide",
            "gemm_i4_gelu_k64",
            "gemm_i4_gelu_wide",
            "gemm_i4_residual_k64",
            "gemm_i4_residual_wide",
            "gemm_i8_gelu_half",
            "gemm_i8_gelu_half_large",
            "gemm_i8_residual_half",
            "gemm_i8_residual_half_large",
            "gemm_i4_gelu_half",
            "gemm_i4_gelu_half_large",
            "gemm_i4_residual_half",
            "gemm_i4_residual_half_large",
            "gemm_i8_gelu_ping16",
            "gemm_i8_gelu_ping16_large",
            "gemm_i8_gelu_ping32",
            "gemm_i8_gelu_ping32_large",
            "gemm_i8_gelu_matrix",
            "gemm_i8_gelu_matrix_large",
            "gemm_i8_residual_ping16",
            "gemm_i8_residual_ping16_large",
            "gemm_i8_residual_ping32",
            "gemm_i8_residual_ping32_large",
            "gemm_i8_residual_matrix",
            "gemm_i8_residual_matrix_large",
            "gemm_i4_gelu_ping16",
            "gemm_i4_gelu_ping16_large",
            "gemm_i4_gelu_ping32",
            "gemm_i4_gelu_ping32_large",
            "gemm_i4_gelu_matrix",
            "gemm_i4_gelu_matrix_large",
            "gemm_i4_residual_ping16",
            "gemm_i4_residual_ping16_large",
            "gemm_i4_residual_ping32",
            "gemm_i4_residual_ping32_large",
            "gemm_i4_residual_matrix",
            "gemm_i4_residual_matrix_large",
            "unpack_i4",
            "unpack_i8",
            "quantize_i4",
            "quantize_i8",
            "gemm_bf",
            "gemv_bf",
            "layer_mod",
            "residual",
            "add_bf",
            "silu_bf",
            "gelu_half",
            "rms_bf",
            "cast_bf_half",
            "norm_heads",
            "nag_blend",
            "lora_fold",
            "lora_fold_simd",
            "lora_fold_simd_half",
            "heads_layout",
            "attention_shared",
            "compact_heads",
            "patchify",
            "progressive_lift",
            "progressive_dct_lift",
            "refine_latent",
            "anchor_residual",
            "anchor_apply",
            "euler_update",
            "er_sde_update",
            "euler_cfg_update",
            "er_sde_cfg_update",
            "vae_conv",
            "vae_conv_wide",
            "vae_conv_stripe",
            "vae_conv_residual",
            "vae_norm",
            "vae_add",
            "vae_split",
            "vae_attention",
            "vae_attention_wide",
            "vae_attention_group4",
            "vae_attention_packed",
            "vae_attention_packed24",
            "vae_attention_packed_shared",
            "vae_attention_packed_mixed",
            "vae_pool_kv",
            "vae_attention_local8",
            "vae_attention_packed48",
            "vae_attention_group8",
            "text_gemm",
            "text_norm",
            "text_rope",
            "text_attention",
            "text_add",
            "text_bias",
            "text_swiglu",
            "text_gelu",
            "fx_extract",
            "fx_blur",
            "fx_composite",
        ] {
            let experimental_sparse =
                sparse_exec_kernel_names().contains(&name) && name != "attention_sparse_spatial";
            let belongs = match stage {
                "sparse-bench" => sparse_exec_kernel_names().contains(&name),
                "vfx" => name.starts_with("fx_"),
                "text" => name.starts_with("text_") || name == "lora_fold",
                "vae" => {
                    name.starts_with("vae_")
                        && match name {
                            "vae_attention_wide" => false,
                            "vae_attention_group4" => vae_queries == 32,
                            "vae_attention_packed" => vae_queries == 32,
                            "vae_attention_packed24" => vae_queries == 24,
                            "vae_attention_packed_shared" => vae_queries == 32,
                            "vae_attention_packed_mixed" => vae_queries == 32,
                            "vae_attention_packed48" => vae_queries == 48,
                            "vae_attention_group8" => vae_queries == 64,
                            "vae_attention" => vae_queries == 16,
                            _ => true,
                        }
                }
                "quant-projection-bench" => {
                    name.starts_with("gemm_i")
                        || name.starts_with("unpack_i")
                        || name.starts_with("quantize_i")
                        || matches!(
                            name,
                            "gemm_half_gelu"
                                | "gemm_half_gelu_large"
                                | "gemm_half_residual"
                                | "gemm_half_residual_large"
                        )
                }
                "dit" => {
                    !experimental_sparse
                        && !(name.starts_with("gemm_i")
                            && (name.contains("_half")
                                || name.contains("_ping")
                                || name.contains("_matrix")
                                || name.contains("_k64")
                                || (name.contains("_wide")
                                    && (name.contains("_gelu") || name.contains("_residual"))))
                            && !(options.quant_adaptive
                                && matches!(name, "gemm_i8_gelu_k64" | "gemm_i8_residual_k64")))
                        && !matches!(
                            name,
                            "attention_direct_load" | "attention_skip_scale" | "attention_float_v"
                        )
                        && !matches!(
                            name,
                            "attention_transpose_k" | "attention_swizzle32" | "attention_swizzle64"
                        )
                        && !name.starts_with("gemm_half_gelu_k")
                        && !name.starts_with("gemm_half_residual_k")
                        && !name.starts_with("gemm_half_gelu_reg")
                        && !name.starts_with("gemm_half_residual_reg")
                        && !name.starts_with("gemm_half_gelu_load")
                        && !name.starts_with("gemm_half_residual_load")
                        && !name.starts_with("fx_")
                        && !name.starts_with("lora_fold_simd")
                        && !name.starts_with("text_")
                        && !name.starts_with("vae_")
                        && (!name.starts_with("gemm_tile_") || name == "gemm_tile_128x64")
                        && !matches!(
                            name,
                            "attention_group2" | "attention_group16" | "attention_group16_wide"
                        )
                        && !matches!(
                            name,
                            "gemm_half_ping16" | "gemm_half_ping32" | "gemm_half_wide64"
                        )
                }
                "all" => !experimental_sparse,
                _ => false,
            };
            if !belongs {
                continue;
            }
            let f = lib.get_function(name, None).map_err(anyhow::Error::msg)?;
            p.insert(
                name,
                d.new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?,
            );
        }
        Ok(Self {
            d,
            q,
            p,
            final_hybrid_every: options.final_hybrid_every,
            final_hybrid_radius: options.final_hybrid_radius,
            pool_every: options.pool_every,
            pool_local: options.pool_local,
            pool_active: Default::default(),
            pv_budget: 0.,
            pv_stats: None,
            pv_active: Default::default(),
            sparse: None,
            sparse_active: Default::default(),
            sparse_layer_budget: Default::default(),
            mlp_sparse: None,
            mlp_sparse_active: Default::default(),
            mlp_calibrate: Default::default(),
            half_pv: options.half_pv,
            fuse_gelu: options.fuse_gelu,
            fuse_residual: options.fuse_residual,
            direct_attention: options.direct_attention,
            shape_quant: options.shape_quant,
            quant_adaptive: options.quant_adaptive,
            quant_scratch: Default::default(),
            vae_queries: options.vae_queries,
            vae_query_chunk: options.vae_query_chunk,
            attention_head_chunk: options.attention_head_chunk,
            vae_half_pv: options.vae_half_pv,
            vae_shared_tile: options.vae_shared_tile,
            vae_packed_kv: options.vae_packed_kv,
            vae_reuse: options.vae_reuse,
            fast_vae: options.fast_vae,
            reuse_encoder: options.reuse_encoder,
            direct_v: options.direct_v,
            qkv_tile: options.qkv_tile,
            mlp_rows: options.mlp_rows,
            mlp_wide: options.mlp_wide,
            large_tiles: options.large_tiles,
            profile_self: options.profile_self,
            profile_active: Default::default(),
            profile_ms: Default::default(),
            self_profile: Default::default(),
            wide_attention: options.wide_attention,
            nag: options.nag,
            nag_enabled: stage == "dit"
                && options.guidance == 1.
                && options.negative_context
                && options.nag.active(),
            cfg_negative: Default::default(),
            nag_active: Default::default(),
            lora: None,
            attention_groups: options.attention_groups,
            encoder: Default::default(),
            dispatch_count: Default::default(),
            encoder_count: Default::default(),
            encode_ms: Default::default(),
            gpu_ms: Default::default(),
            wait_ms: Default::default(),
            timed_buffers: Default::default(),
        })
    }
    pub(crate) fn alloc(&self, bytes: usize) -> Buffer {
        self.d
            .new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
    }
    pub(crate) fn data(&self, b: &[u8]) -> Buffer {
        self.d.new_buffer_with_data(
            b.as_ptr().cast(),
            b.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }
    pub(crate) fn fp16_from_bf16(&self, source: &[u8]) -> Buffer {
        let out = self.alloc(source.len());
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out.contents().cast::<u16>(), source.len() / 2)
        };
        convert_bf16_to_fp16(source, dst);
        out
    }
    pub(crate) fn begin_pass(&self, cmd: &CommandBufferRef) {
        if self.reuse_encoder {
            assert!(self.encoder.borrow().is_none());
            *self.encoder.borrow_mut() = Some(cmd.new_compute_command_encoder().to_owned());
            self.encoder_count.set(self.encoder_count.get() + 1);
        }
    }
    pub(crate) fn end_pass(&self) {
        if let Some(e) = self.encoder.borrow_mut().take() {
            e.end_encoding();
        }
    }
    pub(crate) fn reset_metrics(&self) {
        self.dispatch_count.set(0);
        self.encoder_count.set(0);
        self.encode_ms.set(0.);
        self.gpu_ms.set(0.);
        self.wait_ms.set(0.);
        self.timed_buffers.set(0);
    }
    pub(crate) fn metrics(&self) -> Value {
        json!({"dispatches":self.dispatch_count.get(),"encoders":self.encoder_count.get(),
            "dispatch_encode_ms":self.encode_ms.get(),"commit_wait_ms":self.wait_ms.get(),
            "gpu_command_ms":self.gpu_ms.get(),"timed_command_buffers":self.timed_buffers.get()})
    }
    pub(crate) fn dispatch(
        &self,
        cmd: &CommandBufferRef,
        name: &str,
        b: &[&Buffer],
        params: &[&[u32]],
        grid: MTLSize,
        group: usize,
        groups: bool,
    ) {
        self.dispatch_offsets(cmd, name, b, &[], params, grid, group, groups);
    }
    pub(crate) fn dispatch_offsets(
        &self,
        cmd: &CommandBufferRef,
        name: &str,
        b: &[&Buffer],
        offsets: &[usize],
        params: &[&[u32]],
        grid: MTLSize,
        group: usize,
        groups: bool,
    ) {
        let t = Instant::now();
        let active = self.encoder.borrow();
        let e = if let Some(e) = active.as_ref() {
            e.as_ref()
        } else {
            self.encoder_count.set(self.encoder_count.get() + 1);
            cmd.new_compute_command_encoder()
        };
        e.set_compute_pipeline_state(&self.p[name]);
        for (i, v) in b.iter().enumerate() {
            e.set_buffer(
                i as u64,
                Some(v),
                offsets.get(i).copied().unwrap_or(0) as u64,
            );
        }
        for (i, v) in params.iter().enumerate() {
            e.set_bytes(
                (b.len() + i) as u64,
                std::mem::size_of_val(*v) as u64,
                v.as_ptr().cast::<c_void>(),
            );
        }
        if groups {
            e.dispatch_thread_groups(grid, size(group, 1))
        } else {
            e.dispatch_threads(grid, size(group, 1))
        }
        if active.is_some() {
            // MTLBarrierScopeBuffers = 1. All subsequent dispatches may read/write
            // the same workspace; preserve RAW, WAR and WAW dependencies.
            #[allow(unexpected_cfgs)]
            unsafe {
                use objc::{msg_send, sel, sel_impl};
                let _: () = msg_send![e,memoryBarrierWithScope:1u64];
            }
        } else {
            e.end_encoding();
        }
        self.dispatch_count.set(self.dispatch_count.get() + 1);
        self.encode_ms
            .set(self.encode_ms.get() + t.elapsed().as_secs_f64() * 1000.);
    }
    pub(crate) fn linear(
        &self,
        c: &CommandBufferRef,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        bf: bool,
    ) {
        let s = [m as u32, n as u32, k as u32];
        if bf && m == 1 {
            self.dispatch(c, "gemv_bf", &[x, w, y], &[&s], size(n, 1), 32, true)
        } else {
            self.dispatch(
                c,
                if bf {
                    "gemm_bf"
                } else if k % 32 == 0 {
                    "gemm_half_wide32"
                } else {
                    "gemm_half"
                },
                &[x, w, y],
                &[&s],
                size(n.div_ceil(64), m.div_ceil(64)),
                128,
                true,
            )
        }
    }
    #[allow(unexpected_cfgs)]
    pub(crate) fn finish(&self, c: &CommandBufferRef) -> Result<f64> {
        self.end_pass();
        let t = Instant::now();
        c.commit();
        c.wait_until_completed();
        if c.status() != MTLCommandBufferStatus::Completed {
            use objc::{msg_send, sel, sel_impl};
            let detail = unsafe {
                let error: *mut objc::runtime::Object = msg_send![c, error];
                if error.is_null() {
                    "unknown Metal error".to_owned()
                } else {
                    let code: isize = msg_send![error, code];
                    let desc: *mut objc::runtime::Object = msg_send![error, localizedDescription];
                    let ptr: *const std::ffi::c_char = msg_send![desc, UTF8String];
                    let msg = if ptr.is_null() {
                        "no description".to_owned()
                    } else {
                        std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
                    };
                    format!("{code}: {msg}")
                }
            };
            bail!("GPU command failed ({:?}): {}", c.status(), detail);
        }
        let wait = t.elapsed().as_secs_f64() * 1000.;
        self.wait_ms.set(self.wait_ms.get() + wait);
        unsafe {
            use objc::{msg_send, sel, sel_impl};
            let start: f64 = msg_send![c, GPUStartTime];
            let end: f64 = msg_send![c, GPUEndTime];
            if start > 0. && end >= start {
                self.gpu_ms.set(self.gpu_ms.get() + (end - start) * 1000.);
                self.timed_buffers.set(self.timed_buffers.get() + 1);
            }
        }
        Ok(wait)
    }
}
