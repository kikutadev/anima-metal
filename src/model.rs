use super::*;

pub(crate) struct Weights<'a> {
    pub(crate) st: SafeTensors<'a>,
}
impl Weights<'_> {
    pub(crate) fn get(&self, g: &Gpu, key: &str, shape: &[usize], fp16: bool) -> Result<Buffer> {
        let k = if self
            .st
            .tensor("net.blocks.0.self_attn.q_proj.weight")
            .is_ok()
        {
            format!("net.{key}")
        } else {
            format!("model.diffusion_model.{key}")
        };
        let t = self.st.tensor(&k).with_context(|| k.clone())?;
        ensure!(
            t.shape() == shape && t.dtype() == Dtype::BF16,
            "unexpected shape/dtype {k}"
        );
        if let Some(adapter) = &g.lora {
            if let Some(buf) = adapter.fold(g, &k, &t, fp16)? {
                return Ok(buf);
            }
        }
        Ok(if fp16 {
            g.fp16_from_bf16(t.data())
        } else {
            g.data(t.data())
        })
    }
}
#[derive(Clone)]
pub(crate) enum Kv {
    Weights { k: Buffer, v: Buffer, nk: Buffer },
    Cached { k: Buffer, v: Buffer, stored: usize },
}
pub(crate) struct Attn {
    pub(crate) q: Buffer,
    pub(crate) kv: Kv,
    pub(crate) o: Buffer,
    pub(crate) nq: Buffer,
    pub(crate) negative: Option<NegativeKv>,
}
impl Attn {
    pub(crate) fn load(g: &Gpu, w: &Weights, p: &str, context: usize) -> Result<Self> {
        let get = |n: &str, s: &[usize]| w.get(g, &format!("{p}.{n}.weight"), s, true);
        Ok(Self {
            q: get("q_proj", &[D, D])?,
            kv: Kv::Weights {
                k: get("k_proj", &[D, context])?,
                v: get("v_proj", &[D, context])?,
                nk: get("k_norm", &[128])?,
            },
            o: get("output_proj", &[D, D])?,
            nq: get("q_norm", &[128])?,
            negative: None,
        })
    }
}
pub(crate) struct Mod {
    pub(crate) a: Buffer,
    pub(crate) b: Buffer,
}
impl Mod {
    pub(crate) fn load(g: &Gpu, w: &Weights, p: &str, out: usize) -> Result<Self> {
        Ok(Self {
            a: w.get(g, &format!("{p}.1.weight"), &[256, D], false)?,
            b: w.get(g, &format!("{p}.2.weight"), &[out, 256], false)?,
        })
    }
}
pub(crate) enum MlpWeight {
    Dense(Buffer),
    I8 {
        packed: Buffer,
        scales: Buffer,
    },
    I4 {
        packed: Buffer,
        scales: Buffer,
        offsets: Buffer,
    },
}
impl MlpWeight {
    pub(crate) fn load(
        g: &Gpu,
        w: &Weights,
        key: &str,
        n: usize,
        k: usize,
        bits: u32,
    ) -> Result<Self> {
        if bits == 16 {
            return Ok(Self::Dense(w.get(g, key, &[n, k], true)?));
        }
        ensure!(
            (bits == 8 || bits == 4) && k % 64 == 0,
            "unsupported MLP quantization"
        );
        let source = w.get(g, key, &[n, k], false)?;
        if bits == 4 {
            let packed = g.alloc(n * k / 2);
            let scales = g.alloc(n * k / 64 * 2);
            let offsets = g.alloc(n * k / 64 * 2);
            let c = g.q.new_command_buffer();
            g.dispatch(
                c,
                "quantize_i4",
                &[&source, &packed, &scales, &offsets],
                &[],
                size(n * k / 64, 1),
                32,
                true,
            );
            g.finish(c)?;
            return Ok(Self::I4 {
                packed,
                scales,
                offsets,
            });
        }
        let packed = g.alloc(n * k);
        let scales = g.alloc(n * k / 64 * 2);
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "quantize_i8",
            &[&source, &packed, &scales],
            &[],
            size(n * k / 64, 1),
            32,
            true,
        );
        g.finish(c)?;
        Ok(Self::I8 { packed, scales })
    }
    pub(crate) fn linear(
        &self,
        g: &Gpu,
        c: &CommandBufferRef,
        x: &Buffer,
        y: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        input_offset: usize,
        output_offset: usize,
        lut: Option<&Buffer>,
    ) {
        if let Some(lut) = lut {
            if !matches!(self, Self::Dense(_)) {
                self.quantized_epilogue(
                    g,
                    c,
                    x,
                    y,
                    m,
                    n,
                    k,
                    input_offset,
                    output_offset,
                    lut,
                    false,
                );
                return;
            }
        }
        let shape = [m as u32, n as u32, k as u32];
        let large = g.large_tiles && m >= 4096 && matches!(self, Self::Dense(_));
        let wide = large && g.mlp_wide && lut.is_some();
        let grid = size(
            n.div_ceil(if wide { 128 } else { 64 }),
            m.div_ceil(if large && !wide { 128 } else { 64 }),
        );
        let threads = if large { 256 } else { 128 };
        let offsets = [input_offset, 0, output_offset, 0];
        match self {
            Self::Dense(w) => {
                if let Some(lut) = lut {
                    g.dispatch_offsets(
                        c,
                        if wide {
                            "gemm_half_gelu_wide"
                        } else if large {
                            "gemm_half_gelu_large"
                        } else {
                            "gemm_half_gelu"
                        },
                        &[x, w, y, lut],
                        &offsets,
                        &[&shape],
                        grid,
                        threads,
                        true,
                    );
                } else {
                    g.dispatch_offsets(
                        c,
                        if large {
                            "gemm_tile_128x64"
                        } else {
                            "gemm_half_wide32"
                        },
                        &[x, w, y],
                        &offsets,
                        &[&shape],
                        grid,
                        threads,
                        true,
                    );
                }
            }
            Self::I4 {
                packed,
                scales,
                offsets: base,
            } => g.dispatch_offsets(
                c,
                if g.shape_quant && n > k {
                    "gemm_i4_wide"
                } else {
                    "gemm_i4"
                },
                &[x, packed, y, scales, base],
                &offsets,
                &[&shape],
                grid,
                128,
                true,
            ),
            Self::I8 { packed, scales } => g.dispatch_offsets(
                c,
                if g.shape_quant && n < k {
                    "gemm_i8_wide"
                } else {
                    "gemm_i8"
                },
                &[x, packed, y, scales],
                &offsets,
                &[&shape],
                grid,
                128,
                true,
            ),
        }
    }
    pub(crate) fn unpack(
        &self,
        g: &Gpu,
        c: &CommandBufferRef,
        scratch: &Buffer,
        n: usize,
        k: usize,
    ) {
        let count = n * k;
        assert!(k % 64 == 0 && scratch.length() >= (count * 2) as u64);
        let shape = [count as u32];
        match self {
            Self::I4 {
                packed,
                scales,
                offsets,
            } => g.dispatch(
                c,
                "unpack_i4",
                &[packed, scales, offsets, scratch],
                &[&shape],
                size(count / 8, 1),
                256,
                false,
            ),
            Self::I8 { packed, scales } => g.dispatch(
                c,
                "unpack_i8",
                &[packed, scales, scratch],
                &[&shape],
                size(count / 8, 1),
                256,
                false,
            ),
            Self::Dense(_) => unreachable!("unpack needs packed weights"),
        }
    }
    pub(crate) fn quantized_epilogue(
        &self,
        g: &Gpu,
        c: &CommandBufferRef,
        x: &Buffer,
        y: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        input_offset: usize,
        output_offset: usize,
        epilogue: &Buffer,
        residual: bool,
    ) {
        let (packed, scales, offsets, q4) = match self {
            Self::I4 {
                packed,
                scales,
                offsets,
            } => (packed, scales, offsets, true),
            Self::I8 { packed, scales } => (packed, scales, scales, false),
            Self::Dense(_) => unreachable!("quantized epilogue requires packed weights"),
        };
        let large = g.large_tiles && m >= 4096;
        // One shared 32 MiB expansion buffer, reused in queue order. Only the
        // measured candidate shapes use staging; all other weights stay packed.
        if g.quant_adaptive && q4 && residual && m >= 2880 && n == D && k == MLP {
            let mut slot = g.quant_scratch.borrow_mut();
            let scratch = slot.get_or_insert_with(|| g.alloc(D * MLP * 2));
            self.unpack(g, c, scratch, n, k);
            g.dispatch_offsets(
                c,
                if large {
                    "gemm_half_residual_large"
                } else {
                    "gemm_half_residual"
                },
                &[x, scratch, y, epilogue],
                &[input_offset, 0, output_offset, 0],
                &[&[m as u32, n as u32, k as u32]],
                size(n.div_ceil(64), m.div_ceil(if large { 128 } else { 64 })),
                if large { 256 } else { 128 },
                true,
            );
            return;
        }
        if g.quant_adaptive && !q4 && large && m >= 5120 {
            g.dispatch_offsets(
                c,
                if residual {
                    "gemm_i8_residual_k64"
                } else {
                    "gemm_i8_gelu_k64"
                },
                &[x, packed, y, scales, offsets, epilogue],
                &[input_offset, 0, output_offset],
                &[&[m as u32, n as u32, k as u32]],
                size(n.div_ceil(64), m.div_ceil(128)),
                256,
                true,
            );
            return;
        }
        let name = match (q4, residual, large) {
            (false, false, false) => "gemm_i8_gelu",
            (false, false, true) => "gemm_i8_gelu_large",
            (false, true, false) => "gemm_i8_residual",
            (false, true, true) => "gemm_i8_residual_large",
            (true, false, false) => "gemm_i4_gelu",
            (true, false, true) => "gemm_i4_gelu_large",
            (true, true, false) => "gemm_i4_residual",
            (true, true, true) => "gemm_i4_residual_large",
        };
        g.dispatch_offsets(
            c,
            name,
            &[x, packed, y, scales, offsets, epilogue],
            &[input_offset, 0, output_offset],
            &[&[m as u32, n as u32, k as u32]],
            size(n.div_ceil(64), m.div_ceil(if large { 128 } else { 64 })),
            if large { 256 } else { 128 },
            true,
        );
    }
}
pub(crate) struct Block {
    pub(crate) index: usize,
    pub(crate) sa: Attn,
    pub(crate) ca: Attn,
    pub(crate) mlp1: MlpWeight,
    pub(crate) mlp2: MlpWeight,
    pub(crate) mods: [Mod; 3],
}
impl Block {
    pub(crate) fn load(g: &Gpu, w: &Weights, i: usize, bits: u32) -> Result<Self> {
        let bits = if bits == 4 && (i < 2 || i >= 26) {
            8
        } else {
            bits
        };
        let p = format!("blocks.{i}");
        let name = |s: &str| format!("{p}.{s}");
        Ok(Self {
            index: i,
            sa: Attn::load(g, w, &name("self_attn"), D)?,
            ca: Attn::load(g, w, &name("cross_attn"), 1024)?,
            mlp1: MlpWeight::load(g, w, &name("mlp.layer1.weight"), MLP, D, bits)?,
            mlp2: MlpWeight::load(g, w, &name("mlp.layer2.weight"), D, MLP, bits)?,
            mods: [
                Mod::load(g, w, &name("adaln_modulation_self_attn"), 3 * D)?,
                Mod::load(g, w, &name("adaln_modulation_cross_attn"), 3 * D)?,
                Mod::load(g, w, &name("adaln_modulation_mlp"), 3 * D)?,
            ],
        })
    }
}
pub(crate) struct Denoiser {
    pub(crate) blocks: Vec<Block>,
    pub(crate) patch: Buffer,
    pub(crate) t1: Buffer,
    pub(crate) t2: Buffer,
    pub(crate) tn: Buffer,
    pub(crate) final_mod: Mod,
    pub(crate) final_w: Buffer,
}
impl Denoiser {
    pub(crate) fn load(
        g: &Gpu,
        w: &Weights,
        work: &Work,
        cached_tokens: Option<usize>,
        bits: u32,
        negative: Option<&NegativeContext>,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(28);
        for i in 0..28 {
            blocks.push(objc::rc::autoreleasepool(|| -> Result<Block> {
                let mut block = Block::load(g, w, i, bits)?;
                if let Some(n) = negative {
                    let proj = g.alloc(n.logical * D * 2);
                    block.ca.negative = Some(
                        work.project_text(g, &block.ca, &n.buffer, n.logical, n.stored, &proj)?,
                    );
                }
                if let Some(stored) = cached_tokens {
                    work.cache_text(g, &mut block.ca, stored)
                        .with_context(|| format!("cache text KV block {i}"))?;
                }
                Ok(block)
            })?);
        }
        Ok(Self {
            blocks,
            patch: w.get(g, "x_embedder.proj.1.weight", &[D, 68], false)?,
            t1: w.get(g, "t_embedder.1.linear_1.weight", &[D, D], false)?,
            t2: w.get(g, "t_embedder.1.linear_2.weight", &[3 * D, D], false)?,
            tn: w.get(g, "t_embedding_norm.weight", &[D], false)?,
            final_mod: Mod::load(g, w, "final_layer.adaln_modulation", 2 * D)?,
            final_w: w.get(g, "final_layer.linear.weight", &[64, D], false)?,
        })
    }
}
