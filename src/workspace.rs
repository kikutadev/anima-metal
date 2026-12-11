use super::*;

pub(crate) struct Work {
    pub(crate) m: usize,
    pub(crate) s: usize,
    pub(crate) x: Buffer,
    pub(crate) ctx: Buffer,
    pub(crate) emb: Buffer,
    pub(crate) ada: Buffer,
    pub(crate) cos: Buffer,
    pub(crate) sin: Buffer,
    pub(crate) mod1: Buffer,
    pub(crate) mod2: Buffer,
    pub(crate) h: Buffer,
    pub(crate) proj: Buffer,
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    pub(crate) y: Buffer,
    pub(crate) z: Buffer,
    pub(crate) ff: Buffer,
    pub(crate) mlp_rows: usize,
    pub(crate) gelu: Buffer,
    pub(crate) nag_out: Option<Buffer>,
    pub(crate) pool: Option<(Buffer, Buffer, usize, usize)>,
    pub(crate) region_mass: Option<Buffer>,
}
extern "C" {
    fn erff(x: f32) -> f32;
}
pub(crate) fn gelu_lut() -> Vec<u16> {
    // Match FP16 intermediate rounding in the reference GELU, not a new activation.
    let h = |x: f32| f16::from_f32(x).to_f32();
    (0..=65535u16)
        .map(|i| {
            let x = f16::from_bits(i).to_f32();
            let z = h(x / std::f32::consts::SQRT_2);
            let e = h(unsafe { erff(z) });
            f16::from_f32(h(x * h(1. + e)) / 2.).to_bits()
        })
        .collect()
}
impl Work {
    pub(crate) fn new(g: &Gpu, dir: &Path, ctx: &Path, m: usize, s: usize) -> Result<Self> {
        let read = |name: &str, n: usize| -> Result<Buffer> {
            let b = fs::read(dir.join(name))?;
            ensure!(b.len() == n, "size mismatch {name}");
            Ok(g.data(&b))
        };
        let ctx = fs::read(ctx)?;
        ensure!(ctx.len() == s * 1024 * 2, "context length");
        let mut w = Self::allocate(g, &ctx, m, s)?;
        w.x = read("x.bin", m * D * 2)?;
        w.emb = read("emb.bin", D * 2)?;
        w.ada = read("ada.bin", 3 * D * 2)?;
        w.cos = read("cos.bin", m * 64 * 4)?;
        w.sin = read("sin.bin", m * 64 * 4)?;
        Ok(w)
    }
    pub(crate) fn allocate(g: &Gpu, ctx: &[u8], m: usize, s: usize) -> Result<Self> {
        ensure!(ctx.len() == s * 1024 * 2, "context length");
        let a = |n: usize| g.alloc(n * 2);
        let rows = g.mlp_rows;
        let mlp_rows = if rows == 0 { m } else { rows.min(m) };
        Ok(Self {
            m,
            s,
            x: a(m * D),
            ctx: g.fp16_from_bf16(ctx),
            emb: a(D),
            ada: a(3 * D),
            cos: g.alloc(m * 64 * 4),
            sin: g.alloc(m * 64 * 4),
            mod1: a(256),
            mod2: a(3 * D),
            h: a(m * D),
            proj: a(m.max(s) * D),
            q: a(m * D),
            k: a(m.max(s) * D),
            v: a(m.max(s) * D),
            y: a(if g.direct_attention { 1 } else { m * D }),
            z: a(if g.fuse_residual { 1 } else { m * D }),
            ff: a(mlp_rows * MLP),
            mlp_rows,
            gelu: g.data(bytes(&gelu_lut())),
            nag_out: g.nag_enabled.then(|| a(m * D)),
            pool: None,
            region_mass: None,
        })
    }
    // These two workspaces are mutually exclusive during the merged span.
    // Keep original residuals and positional encoding, but alias scratch
    // allocations rather than doubling their physical footprint.
    pub(crate) fn region_view(&self, g: &Gpu, pos: &[(f32, f32)], mass: &[f32]) -> Self {
        let m = pos.len();
        let (co, si) = region_rope(pos);
        Self {
            m,
            s: self.s,
            x: g.alloc(m * D * 2),
            ctx: self.ctx.clone(),
            emb: self.emb.clone(),
            ada: self.ada.clone(),
            cos: g.data(bytes(&co)),
            sin: g.data(bytes(&si)),
            mod1: self.mod1.clone(),
            mod2: self.mod2.clone(),
            h: self.h.clone(),
            proj: self.proj.clone(),
            q: self.q.clone(),
            k: self.k.clone(),
            v: self.v.clone(),
            y: self.y.clone(),
            z: self.z.clone(),
            ff: self.ff.clone(),
            mlp_rows: self.mlp_rows.min(m),
            gelu: self.gelu.clone(),
            nag_out: self.nag_out.clone(),
            pool: None,
            region_mass: Some(g.data(bytes(mass))),
        }
    }
    pub(crate) fn adaptive_mlp<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        b: &Block,
        h: usize,
        w: usize,
        roi: [f32; 4],
        threshold: f32,
    ) -> Result<usize> {
        self.block_attention(g, c, b)?;
        let scores = g.alloc(h * w);
        g.dispatch(
            c,
            "region_mlp_similarity",
            &[&self.h, &scores],
            &[&[w as u32, h as u32]],
            size(h * w / 4, 1),
            32,
            true,
        );
        g.finish(c)?;
        let score =
            unsafe { std::slice::from_raw_parts(scores.contents().cast::<f32>(), h * w / 4) };
        let (map, reverse, mass, _) = region_layout_filtered(h, w, roi, Some((score, threshold)));
        let m = mass.len();
        *c = g.q.new_command_buffer();
        g.begin_pass(c);
        if self.m - m < self.m / 20 {
            self.mlp(g, c, b)?;
            return Ok(self.m);
        }
        let mp = g.data(bytes(&map));
        let rev = g.data(bytes(&reverse));
        let mb = g.data(bytes(&mass));
        // q/k/v are dead after both attention operations. Reuse as packed
        // half MLP input, BF16 residual, and saved BF16 residual respectively.
        let small = Self {
            m,
            s: self.s,
            x: self.k.clone(),
            ctx: self.ctx.clone(),
            emb: self.emb.clone(),
            ada: self.ada.clone(),
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            mod1: self.mod1.clone(),
            mod2: self.mod2.clone(),
            h: self.q.clone(),
            proj: self.proj.clone(),
            q: self.q.clone(),
            k: self.k.clone(),
            v: self.v.clone(),
            y: self.y.clone(),
            z: self.z.clone(),
            ff: self.ff.clone(),
            mlp_rows: self.mlp_rows.min(m),
            gelu: self.gelu.clone(),
            nag_out: self.nag_out.clone(),
            pool: None,
            region_mass: None,
        };
        g.dispatch(
            c,
            "region_merge_half",
            &[&self.h, &mp, &small.h],
            &[&[m as u32]],
            size(m * D, 1),
            256,
            false,
        );
        g.dispatch(
            c,
            "region_merge_bf",
            &[&self.x, &mp, &small.x, &self.v],
            &[&[m as u32]],
            size(m * D, 1),
            256,
            false,
        );
        small.mlp(g, c, b)?;
        g.dispatch(
            c,
            "region_restore_bf",
            &[&self.x, &rev, &small.x, &self.v, &mb],
            &[&[self.m as u32]],
            size(self.m * D, 1),
            256,
            false,
        );
        g.finish(c)?;
        *c = g.q.new_command_buffer();
        g.begin_pass(c);
        Ok(m)
    }
    pub(crate) fn project_text(
        &self,
        g: &Gpu,
        attn: &Attn,
        context: &Buffer,
        logical: usize,
        stored: usize,
        proj: &Buffer,
    ) -> Result<NegativeKv> {
        let Kv::Weights { k, v, nk } = &attn.kv else {
            bail!("already cached")
        };
        let bytes = logical * D * 2;
        let compact = stored < logical;
        // When every row is retained, the projected buffers are already
        // in the final head-major layout. Otherwise borrow scratch.
        let full_k = if compact && self.k.length() >= bytes as u64 {
            self.k.clone()
        } else {
            g.alloc(bytes)
        };
        let full_v = if compact && self.v.length() >= bytes as u64 {
            self.v.clone()
        } else {
            g.alloc(bytes)
        };
        let kshape = [logical as u32, H as u32, logical as u32];
        let c = g.q.new_command_buffer();
        g.linear(c, context, k, proj, logical, D, 1024, false);
        g.dispatch(
            c,
            "norm_heads",
            &[proj, nk, &self.cos, &self.sin, &full_k],
            &[&kshape, &[0]],
            size(logical * H, 1),
            32,
            true,
        );
        g.linear(c, context, v, proj, logical, D, 1024, false);
        g.dispatch(
            c,
            "heads_layout",
            &[proj, &full_v],
            &[&kshape, &[0]],
            size(logical * D, 1),
            256,
            false,
        );
        if !compact {
            g.finish(c)?;
            return Ok(NegativeKv {
                k: full_k,
                v: full_v,
                stored,
                logical,
            });
        }
        let ck = g.alloc(stored * D * 2);
        let cv = g.alloc(stored * D * 2);
        for (src, dst) in [(&full_k, &ck), (&full_v, &cv)] {
            g.dispatch(
                c,
                "compact_heads",
                &[src, dst],
                &[&[logical as u32, stored as u32, H as u32]],
                size(stored * D, 1),
                256,
                false,
            );
        }
        g.finish(c)?;
        // Validate suffix really is zero, so the compression is exact.
        for src in [&full_k, &full_v] {
            let values =
                unsafe { std::slice::from_raw_parts(src.contents().cast::<u16>(), logical * D) };
            for head in 0..H {
                ensure!(
                    values[(head * logical + stored) * 128..(head + 1) * logical * 128]
                        .iter()
                        .all(|v| v & 0x7fff == 0),
                    "nonzero projected suffix"
                );
            }
        }
        Ok(NegativeKv {
            k: ck,
            v: cv,
            stored,
            logical,
        })
    }
    pub(crate) fn cache_text(&self, g: &Gpu, attn: &mut Attn, stored: usize) -> Result<()> {
        let kv = self.project_text(g, attn, &self.ctx, self.s, stored, &self.proj)?;
        attn.kv = Kv::Cached {
            k: kv.k,
            v: kv.v,
            stored,
        };
        Ok(())
    }
    pub(crate) fn modulation(&self, g: &Gpu, c: &CommandBufferRef, w: &Mod) {
        g.linear(c, &self.emb, &w.a, &self.mod1, 1, 256, D, true);
        g.linear(c, &self.mod1, &w.b, &self.mod2, 1, 3 * D, 256, true);
        g.dispatch(
            c,
            "add_bf",
            &[&self.mod2, &self.ada],
            &[&[(3 * D) as u32]],
            size(3 * D, 1),
            256,
            false,
        );
        g.dispatch(
            c,
            "layer_mod",
            &[&self.x, &self.mod2, &self.h],
            &[&[self.m as u32, D as u32], &[1]],
            size(self.m, 1),
            256,
            true,
        );
    }
    pub(crate) fn residual(&self, g: &Gpu, c: &CommandBufferRef) {
        g.dispatch(
            c,
            "residual",
            &[&self.x, &self.z, &self.mod2],
            &[&[self.m as u32, D as u32]],
            size(self.m * D, 1),
            256,
            false,
        )
    }
    pub(crate) fn attention<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        w: &Attn,
        cross: bool,
        pooled: bool,
    ) -> Result<()> {
        let n = if cross { self.s } else { self.m };
        let kdim = if cross { 1024 } else { D };
        let context = if cross { &self.ctx } else { &self.h };
        let mut qshape = [self.m as u32, H as u32, n as u32];
        let kshape = [n as u32, H as u32, n as u32];
        let rot = [u32::from(!cross)];
        let spatial = g
            .sparse
            .as_ref()
            .filter(|_| !cross && g.sparse_active.get())
            .and_then(|ss| {
                if self.m == ss.qm.length() as usize / (H * 128 * 2) * 8 {
                    ss.spatial.as_ref()
                } else {
                    ss.mid_spatial.as_ref()
                }
            });
        let (k, v, stored) = if !cross && g.qkv_tile > 0 {
            let Kv::Weights { k, v, nk } = &w.kv else {
                bail!("fused self QKV requires weights")
            };
            let (map, inverse, sp) =
                spatial.map_or((&self.cos, &self.cos, 0), |(a, b, _)| (a, b, 1));
            let shape = [self.m as u32, sp];
            if g.qkv_tile == 128 {
                for (weight, out) in [(&w.q, &self.q), (k, &self.k), (v, &self.v)] {
                    g.dispatch(
                        c,
                        "gemm_half_head_large",
                        &[&self.h, weight, out, map],
                        &[&[self.m as u32, D as u32, D as u32], &[sp]],
                        size(D / 64, self.m.div_ceil(128)),
                        256,
                        true,
                    );
                }
            } else {
                g.dispatch(
                    c,
                    if g.qkv_tile == 64 {
                        "gemm_qkv_64"
                    } else {
                        "gemm_qkv_32"
                    },
                    &[&self.h, &w.q, k, v, &self.q, &self.k, &self.v, map],
                    &[&shape],
                    size(D / g.qkv_tile, self.m.div_ceil(64)),
                    if g.qkv_tile == 64 { 384 } else { 192 },
                    true,
                );
            }
            g.dispatch(
                c,
                "qk_norm_inplace",
                &[&self.q, &self.k, &w.nq, nk, &self.cos, &self.sin, inverse],
                &[&shape],
                size(self.m * H, 2),
                32,
                true,
            );
            (&self.k, &self.v, n)
        } else {
            g.linear(c, &self.h, &w.q, &self.proj, self.m, D, D, false);
            if let Some((map, _, _)) = spatial {
                g.dispatch(
                    c,
                    "norm_heads_spatial",
                    &[&self.proj, &w.nq, &self.cos, &self.sin, &self.q, map],
                    &[&qshape, &rot],
                    size(self.m * H, 1),
                    32,
                    true,
                );
            } else {
                g.dispatch(
                    c,
                    "norm_heads",
                    &[&self.proj, &w.nq, &self.cos, &self.sin, &self.q],
                    &[&qshape, &rot],
                    size(self.m * H, 1),
                    32,
                    true,
                );
            }
            if cross && g.cfg_negative.get() {
                let neg = w.negative.as_ref().context("missing CFG negative K/V")?;
                qshape[2] = neg.logical as u32;
                (&neg.k, &neg.v, neg.stored)
            } else {
                match &w.kv {
                    Kv::Weights { k, v, nk } => {
                        g.linear(c, context, k, &self.proj, n, D, kdim, false);
                        if let Some((map, _, _)) = spatial {
                            g.dispatch(
                                c,
                                "norm_heads_spatial",
                                &[&self.proj, nk, &self.cos, &self.sin, &self.k, map],
                                &[&kshape, &rot],
                                size(n * H, 1),
                                32,
                                true,
                            );
                        } else {
                            g.dispatch(
                                c,
                                "norm_heads",
                                &[&self.proj, nk, &self.cos, &self.sin, &self.k],
                                &[&kshape, &rot],
                                size(n * H, 1),
                                32,
                                true,
                            );
                        }
                        if let Some((map, _, _)) = spatial {
                            g.dispatch(
                                c,
                                "gemm_half_head_spatial",
                                &[context, v, &self.v, map],
                                &[&[n as u32, D as u32, kdim as u32]],
                                size(D.div_ceil(64), n.div_ceil(64)),
                                128,
                                true,
                            );
                        } else if g.direct_v {
                            g.dispatch(
                                c,
                                "gemm_half_head_major",
                                &[context, v, &self.v],
                                &[&[n as u32, D as u32, kdim as u32]],
                                size(D.div_ceil(64), n.div_ceil(64)),
                                128,
                                true,
                            );
                        } else {
                            g.linear(c, context, v, &self.proj, n, D, kdim, false);
                            g.dispatch(
                                c,
                                "heads_layout",
                                &[&self.proj, &self.v],
                                &[&kshape, &[0]],
                                size(n * D, 1),
                                256,
                                false,
                            );
                        }
                        (&self.k, &self.v, n)
                    }
                    Kv::Cached { k, v, stored } => (&*k, &*v, *stored),
                }
            }
        };
        let (k, v, stored) = if pooled {
            let (pk, pv, pw, ph) = self.pool.as_ref().context("missing pool workspace")?;
            ensure!(!cross && stored == self.m, "pool requires full self K/V");
            let divisor = if g.final_hybrid_every > 0 { 16 } else { 4 };
            g.dispatch(
                c,
                if divisor == 16 {
                    "pool_kv_4x4"
                } else {
                    "pool_kv_2x2"
                },
                &[k, v, pk, pv],
                &[&[*pw as u32, *ph as u32]],
                size(self.m * D / divisor, 1),
                256,
                false,
            );
            qshape[2] = (self.m / divisor) as u32;
            (pk, pv, self.m / divisor)
        } else {
            (k, v, stored)
        };
        if !cross {
            self.self_profile_cut(g, c, 0)?;
        }
        let group8 = g.attention_groups == 8
            && !cross
            && g.direct_attention
            && (!g.half_pv || g.wide_attention);
        if let Some(mass) = self.region_mass.as_ref().filter(|_| !cross) {
            g.dispatch(
                c,
                "attention_region_weighted",
                &[&self.q, k, v, &self.proj, mass],
                &[&qshape, &[stored as u32]],
                size(self.m.div_ceil(64), H),
                256,
                true,
            );
        } else if !cross && g.sparse_active.get() {
            let ss = g.sparse.as_ref().unwrap();
            let nq = self.m / 8;
            let nk = self.m / 32;
            for (input, mean, cohesion, block, groups) in [
                (&self.q, &ss.qm, &ss.qc, 8, nq),
                (k, &ss.km, &ss.kc, 32, nk),
            ] {
                g.dispatch(
                    c,
                    "sparse_summary",
                    &[input, mean, cohesion],
                    &[&[self.m as u32, block]],
                    size(groups, H),
                    128,
                    true,
                );
            }
            if nk > 1152 {
                // Bound command duration without changing masks, heads or reduction order.
                self.bounded_cut(g, c, 0, Some(1))?;
                for start in (0..H).step_by(4) {
                    g.dispatch(
                        c,
                        "sparse_screen_4k",
                        &[&ss.qm, &ss.km, &ss.qc, &ss.kc, &ss.mask, &ss.stats],
                        &[
                            &[nq as u32, nk as u32],
                            &[g.sparse_layer_budget.get().to_bits(), ss.cohesion.to_bits()],
                            &[spatial.map_or(0, |(_, _, tw)| *tw as u32)],
                            &[start as u32],
                        ],
                        size(nq / 8, 4),
                        256,
                        true,
                    );
                    self.bounded_cut(g, c, 0, Some(1))?;
                    if let Some((_, order, _)) = spatial {
                        g.dispatch(
                            c,
                            "attention_sparse_spatial_slice",
                            &[&self.q, k, v, &self.proj, &ss.mask, order],
                            &[&qshape, &[stored as u32], &[start as u32]],
                            size(self.m / 64, 4),
                            256,
                            true,
                        );
                    } else {
                        g.dispatch(
                            c,
                            "attention_sparse_screened_slice",
                            &[&self.q, k, v, &self.proj, &ss.mask],
                            &[&qshape, &[stored as u32], &[start as u32]],
                            size(self.m / 64, 4),
                            256,
                            true,
                        );
                    }
                    self.bounded_cut(g, c, 0, Some(2))?;
                }
            } else {
                g.dispatch(
                    c,
                    if nk > 512 {
                        "sparse_screen_3k"
                    } else {
                        "sparse_screen"
                    },
                    &[&ss.qm, &ss.km, &ss.qc, &ss.kc, &ss.mask, &ss.stats],
                    &[
                        &[nq as u32, nk as u32],
                        &[g.sparse_layer_budget.get().to_bits(), ss.cohesion.to_bits()],
                        &[spatial.map_or(0, |(_, _, tw)| *tw as u32)],
                    ],
                    size(nq / 8, H),
                    256,
                    true,
                );
                self.self_profile_cut(g, c, 1)?;
                if let Some((_, order, _)) = spatial {
                    g.dispatch(
                        c,
                        "attention_sparse_spatial",
                        &[&self.q, k, v, &self.proj, &ss.mask, order],
                        &[&qshape, &[stored as u32]],
                        size(self.m / 64, H),
                        256,
                        true,
                    );
                } else {
                    g.dispatch(
                        c,
                        "attention_sparse_screened",
                        &[&self.q, k, v, &self.proj, &ss.mask],
                        &[&qshape, &[stored as u32]],
                        size(self.m / 64, H),
                        256,
                        true,
                    );
                }
            }
        } else if !cross && g.pv_active.get() {
            g.dispatch(
                c,
                "attention_budget_pv",
                &[&self.q, k, v, &self.proj, g.pv_stats.as_ref().unwrap()],
                &[&qshape, &[stored as u32], &[g.pv_budget.to_bits()]],
                size(self.m.div_ceil(64), H),
                256,
                true,
            );
        } else if pooled && g.final_hybrid_every > 0 {
            let (_, _, pw, _) = self.pool.as_ref().unwrap();
            self.bounded_cut(g, c, 0, Some(0))?;
            for start in (0..H).step_by(4) {
                g.dispatch(
                    c,
                    "attention_local4_slice",
                    &[&self.q, k, v, &self.proj, &self.k, &self.v],
                    &[
                        &qshape,
                        &[stored as u32],
                        &[*pw as u32, g.final_hybrid_radius as u32, start as u32],
                    ],
                    size(self.m / 64, 4),
                    256,
                    true,
                );
                self.bounded_cut(g, c, 0, Some(2))?;
            }
        } else if pooled && g.pool_local > 0 {
            let (_, _, pw, _) = self.pool.as_ref().unwrap();
            g.dispatch(
                c,
                "attention_hybrid",
                &[&self.q, k, v, &self.proj, &self.k, &self.v],
                &[
                    &qshape,
                    &[stored as u32],
                    &[*pw as u32, g.pool_local as u32],
                ],
                size(self.m.div_ceil(64), H),
                256,
                true,
            );
        } else if !cross && g.attention_head_chunk > 0 {
            ensure!(
                group8 && g.wide_attention,
                "head chunk requires exact wide attention"
            );
            g.finish(c)?;
            for start in (0..H).step_by(g.attention_head_chunk) {
                *c = g.q.new_command_buffer();
                g.begin_pass(c);
                g.dispatch(
                    c,
                    "attention_group8_head_slice",
                    &[&self.q, k, v, &self.proj],
                    &[&qshape, &[stored as u32], &[start as u32]],
                    size(self.m.div_ceil(64), (H - start).min(g.attention_head_chunk)),
                    256,
                    true,
                );
                g.finish(c)?;
            }
            *c = g.q.new_command_buffer();
            g.begin_pass(c);
        } else {
            g.dispatch(
                c,
                if group8 {
                    if g.half_pv {
                        "attention_group8_wide_half"
                    } else if g.wide_attention {
                        "attention_group8_wide"
                    } else {
                        "attention_group8"
                    }
                } else {
                    match (g.half_pv && !cross, g.direct_attention) {
                        (true, true) => "attention_half_pv_token_major",
                        (false, true) => "attention_token_major",
                        (true, false) => "attention_half_pv",
                        (false, false) => "attention_shared",
                    }
                },
                &[
                    &self.q,
                    k,
                    v,
                    if g.direct_attention {
                        &self.proj
                    } else {
                        &self.y
                    },
                ],
                &[&qshape, &[stored as u32]],
                size(self.m.div_ceil(if group8 { 64 } else { 32 }), H),
                if group8 { 256 } else { 128 },
                true,
            );
        }
        if !g.direct_attention {
            g.dispatch(
                c,
                "heads_layout",
                &[&self.y, &self.proj],
                &[&qshape, &[1]],
                size(self.m * D, 1),
                256,
                false,
            );
        }
        if let Some(neg) = w.negative.as_ref().filter(|_| g.nag_active.get()) {
            let output = self.nag_out.as_ref().expect("NAG workspace");
            g.dispatch(
                c,
                "attention_token_major",
                &[&self.q, &neg.k, &neg.v, output],
                &[
                    &[self.m as u32, H as u32, neg.logical as u32],
                    &[neg.stored as u32],
                ],
                size(self.m.div_ceil(32), H),
                128,
                true,
            );
            g.dispatch(
                c,
                "nag_blend",
                &[&self.proj, output],
                &[&[
                    g.nag.scale.to_bits(),
                    g.nag.tau.to_bits(),
                    g.nag.alpha.to_bits(),
                ]],
                size(self.m, 1),
                256,
                true,
            );
        }
        if !cross {
            self.self_profile_cut(g, c, 2)?;
        }
        if g.fuse_residual {
            self.project_residual(g, c, &self.proj, &w.o, self.m, D, 0);
        } else {
            g.linear(c, &self.proj, &w.o, &self.z, self.m, D, D, false);
            self.residual(g, c);
        }
        Ok(())
    }
    pub(crate) fn project_residual(
        &self,
        g: &Gpu,
        c: &CommandBufferRef,
        input: &Buffer,
        weight: &Buffer,
        rows: usize,
        k: usize,
        offset: usize,
    ) {
        let large = g.large_tiles && rows >= 4096 && (k == MLP || g.qkv_tile == 128);
        let wide = large && g.mlp_wide;
        g.dispatch_offsets(
            c,
            if wide {
                "gemm_half_residual_wide"
            } else if large {
                "gemm_half_residual_large"
            } else {
                "gemm_half_residual"
            },
            &[input, weight, &self.x, &self.mod2],
            &[0, 0, offset, 0],
            &[&[rows as u32, D as u32, k as u32]],
            size(
                D.div_ceil(if wide { 128 } else { 64 }),
                rows.div_ceil(if large && !wide { 128 } else { 64 }),
            ),
            if large { 256 } else { 128 },
            true,
        );
    }
    pub(crate) fn bounded_cut<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        section: usize,
        self_section: Option<usize>,
    ) -> Result<()> {
        let before = g.gpu_ms.get();
        g.finish(c)?;
        if g.profile_active.get() {
            let elapsed = g.gpu_ms.get() - before;
            g.profile_ms.borrow_mut()[section] += elapsed;
            if let Some(sub) = self_section {
                if g.profile_self {
                    g.self_profile.borrow_mut()[sub] += elapsed;
                }
            }
        }
        *c = g.q.new_command_buffer();
        g.begin_pass(c);
        Ok(())
    }
    pub(crate) fn self_profile_cut<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        section: usize,
    ) -> Result<()> {
        if g.profile_active.get() && g.profile_self {
            let before = g.gpu_ms.get();
            g.finish(c)?;
            let elapsed = g.gpu_ms.get() - before;
            g.self_profile.borrow_mut()[section] += elapsed;
            g.profile_ms.borrow_mut()[0] += elapsed;
            *c = g.q.new_command_buffer();
            g.begin_pass(c);
        }
        Ok(())
    }
    pub(crate) fn profile_cut<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        section: usize,
    ) -> Result<()> {
        if g.profile_active.get() {
            let before = g.gpu_ms.get();
            g.finish(c)?;
            if section < 3 {
                g.profile_ms.borrow_mut()[section] += g.gpu_ms.get() - before;
            }
            *c = g.q.new_command_buffer();
            g.begin_pass(c);
        }
        Ok(())
    }
    pub(crate) fn block_attention<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        b: &Block,
    ) -> Result<()> {
        self.modulation(g, c, &b.mods[0]);
        let pooled = (g.final_hybrid_every > 0 && g.pool_active.get())
            || (g.pool_active.get()
                && g.pool_every > 0
                && (2..26).contains(&b.index)
                && b.index % g.pool_every == 0);
        self.attention(g, c, &b.sa, false, pooled)?;
        self.self_profile_cut(g, c, 3)?;
        if !g.profile_self {
            self.profile_cut(g, c, 0)?;
        }
        self.modulation(g, c, &b.mods[1]);
        self.attention(g, c, &b.ca, true, false)?;
        self.profile_cut(g, c, 1)?;
        self.modulation(g, c, &b.mods[2]);
        if self.m > 36864 {
            self.bounded_cut(g, c, 2, None)?;
        }
        Ok(())
    }
    pub(crate) fn block<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        b: &Block,
    ) -> Result<()> {
        self.block_attention(g, c, b)?;
        self.mlp(g, c, b)
    }
    pub(crate) fn mlp<'a>(
        &self,
        g: &'a Gpu,
        c: &mut &'a CommandBufferRef,
        b: &Block,
    ) -> Result<()> {
        // Each token's MLP is independent. Chunk rows, not reduction channels:
        // preserve the original FP32 accumulation order and FP16 GELU rounding.
        let sorted = g
            .mlp_sparse
            .as_ref()
            .and_then(|ms| ms.sorted.as_ref())
            .filter(|_| g.mlp_sparse_active.get());
        let channels = sorted.map_or(MLP, |sort| sort.counts.borrow()[b.index]);
        let compact = sorted.is_some_and(|s| s.compact);
        let sorted_up = if let Some(sort) = sorted {
            let (MlpWeight::Dense(up), MlpWeight::Dense(down)) = (&b.mlp1, &b.mlp2) else {
                unreachable!("sorted MLP requires dense")
            };
            let off = (b.index * MLP + MLP - channels) * 4;
            for (name, src, dst, n) in [
                ("mlp_compact_up", up, &sort.up, channels * D / 8),
                ("mlp_compact_down", down, &sort.down, channels * D),
            ] {
                g.dispatch_offsets(
                    c,
                    name,
                    &[src, dst, &sort.order],
                    &[0, 0, off],
                    &[&[channels as u32]],
                    size(n, 1),
                    256,
                    false,
                );
            }
            Some(MlpWeight::Dense(sort.up.clone()))
        } else {
            None
        };
        for start in (0..self.m).step_by(self.mlp_rows) {
            let rows = (self.m - start).min(self.mlp_rows);
            let offset = start * D * 2;
            let fuse = g.fuse_gelu;
            sorted_up.as_ref().unwrap_or(&b.mlp1).linear(
                g,
                c,
                &self.h,
                &self.ff,
                rows,
                channels,
                D,
                offset,
                0,
                fuse.then_some(&self.gelu),
            );
            if !fuse {
                g.dispatch(
                    c,
                    "gelu_half",
                    &[&self.ff, &self.gelu],
                    &[&[(rows * MLP) as u32]],
                    size(rows * MLP, 1),
                    256,
                    false,
                );
            }
            if let Some(sort) = g
                .mlp_sparse
                .as_ref()
                .and_then(|ms| ms.sorted.as_ref())
                .filter(|_| g.mlp_calibrate.get())
            {
                g.dispatch_offsets(
                    c,
                    "mlp_channel_energy",
                    &[&self.ff, &sort.scores],
                    &[0, b.index * MLP * 4],
                    &[&[rows as u32]],
                    size(MLP, 1),
                    256,
                    false,
                );
            }
            if let (true, MlpWeight::Dense(w)) = (g.fuse_residual, &b.mlp2) {
                let w = sorted.map_or(w, |s| &s.down);
                if compact {
                    let large = g.large_tiles && rows >= 4096;
                    let wide = large && g.mlp_wide;
                    g.dispatch_offsets(
                        c,
                        if wide {
                            "gemm_half_residual_wide"
                        } else if large {
                            "gemm_half_residual_large"
                        } else {
                            "gemm_half_residual"
                        },
                        &[&self.ff, w, &self.x, &self.mod2],
                        &[0, 0, offset, 0],
                        &[&[rows as u32, D as u32, channels as u32]],
                        size(
                            D / (if wide { 128 } else { 64 }),
                            rows.div_ceil(if large && !wide { 128 } else { 64 }),
                        ),
                        if large { 256 } else { 128 },
                        true,
                    );
                } else if let Some(ms) = g.mlp_sparse.as_ref().filter(|_| g.mlp_sparse_active.get())
                {
                    let groups = rows.div_ceil(ms.tile);
                    g.dispatch(
                        c,
                        "mlp_tile_energy",
                        &[&self.ff, &ms.energy],
                        &[&[rows as u32, ms.tile as u32]],
                        size(256, groups),
                        128,
                        true,
                    );
                    g.dispatch(
                        c,
                        "mlp_tile_select",
                        &[&ms.energy, &ms.mask, &ms.stats],
                        &[&[ms.budget.to_bits()], &[b.index as u32]],
                        size(groups, 1),
                        256,
                        true,
                    );
                    g.dispatch_offsets(
                        c,
                        if ms.tile == 128 {
                            "gemm_half_residual_sparse128"
                        } else {
                            "gemm_half_residual_sparse64"
                        },
                        &[&self.ff, w, &self.x, &self.mod2, &ms.mask],
                        &[0, 0, offset, 0, 0],
                        &[&[rows as u32, D as u32, MLP as u32]],
                        size(D / (if ms.tile == 128 { 64 } else { 128 }), groups),
                        256,
                        true,
                    );
                } else {
                    self.project_residual(g, c, &self.ff, w, rows, MLP, offset);
                }
            } else if g.fuse_residual {
                b.mlp2.quantized_epilogue(
                    g, c, &self.ff, &self.x, rows, D, MLP, 0, offset, &self.mod2, true,
                );
            } else {
                b.mlp2
                    .linear(g, c, &self.ff, &self.z, rows, D, MLP, 0, offset, None);
            }
            if self.m > 36864 && (start / self.mlp_rows + 1) % 4 == 0 {
                self.bounded_cut(g, c, 2, None)?;
            }
        }
        if !g.fuse_residual {
            self.residual(g, c);
        }
        self.profile_cut(g, c, 2)?;
        Ok(())
    }
}
