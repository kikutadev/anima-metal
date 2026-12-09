//! Execute one fixed-grid DiT step, including the sampler update.
use super::*;

pub(crate) struct StepBuffers<'a> {
    pub(crate) latent: &'a Buffer,
    pub(crate) patch: &'a Buffer,
    pub(crate) vel: &'a Buffer,
    pub(crate) te: &'a Buffer,
    pub(crate) th: &'a Buffer,
    pub(crate) er: Option<&'a [Buffer; 3]>,
    pub(crate) negative_vel: Option<&'a Buffer>,
    pub(crate) guidance: f32,
    pub(crate) predict_only: bool,
}
#[derive(Clone, Copy)]
pub(crate) struct StepPolicy<'a> {
    pub(crate) h: usize,
    pub(crate) ww: usize,
    pub(crate) i: usize,
    pub(crate) steps: usize,
    pub(crate) sigmas: &'a [f32],
    pub(crate) history_start: usize,
    pub(crate) merge_blocks: usize,
    pub(crate) step_sparse: f32,
    pub(crate) edge_budget: f32,
    pub(crate) full_sparse_active: bool,
    pub(crate) roi: Option<[f32; 4]>,
    pub(crate) mlp_similarity: Option<f32>,
    pub(crate) block_chunk: usize,
}
#[derive(Default)]
pub(crate) struct StepStats {
    pub(crate) merged_tokens: usize,
    pub(crate) merged_peak: u64,
    pub(crate) mlp_rows_trace: Vec<usize>,
}

pub(crate) fn execute(
    g: &Gpu,
    model: &Denoiser,
    work: &Work,
    buffers: StepBuffers<'_>,
    policy: StepPolicy<'_>,
    stats: &mut StepStats,
) -> Result<()> {
    let StepBuffers {
        latent,
        patch,
        vel,
        te,
        th,
        er,
        negative_vel,
        guidance,
        predict_only,
    } = buffers;
    let StepPolicy {
        h,
        ww,
        i,
        steps,
        sigmas,
        history_start,
        merge_blocks,
        step_sparse,
        edge_budget,
        full_sparse_active,
        roi,
        mlp_similarity,
        block_chunk,
    } = policy;
    let (m, n) = (h * ww / 4, h * ww * 16);
    let StepStats {
        merged_tokens,
        merged_peak,
        mlp_rows_trace,
    } = stats;
    objc::rc::autoreleasepool(|| -> Result<()> {
        let embedding = time_embedding(sigmas[i]);
        unsafe {
            std::ptr::copy_nonoverlapping(embedding.as_ptr(), te.contents().cast::<u16>(), D);
        }
        let mut cmd = g.q.new_command_buffer();
        g.begin_pass(cmd);
        g.dispatch(
            cmd,
            "patchify",
            &[latent, patch],
            &[&[h as u32, ww as u32]],
            size(m * 68, 1),
            256,
            false,
        );
        g.linear(cmd, patch, &model.patch, &work.x, m, D, 68, true);
        g.linear(cmd, te, &model.t1, th, 1, D, D, true);
        g.dispatch(
            cmd,
            "silu_bf",
            &[th],
            &[&[D as u32]],
            size(D, 1),
            256,
            false,
        );
        g.linear(cmd, th, &model.t2, &work.ada, 1, 3 * D, D, true);
        g.dispatch(
            cmd,
            "rms_bf",
            &[te, &model.tn, &work.emb],
            &[&[D as u32]],
            size(1, 1),
            256,
            true,
        );
        g.dispatch(
            cmd,
            "silu_bf",
            &[&work.emb],
            &[&[D as u32]],
            size(D, 1),
            256,
            false,
        );
        work.profile_cut(g, &mut cmd, 3)?;
        let merge_start = 28usize.saturating_sub(merge_blocks) / 2;
        let merge_end = merge_start + merge_blocks;
        let mut reduced: Option<(Work, Buffer, Buffer)> = None;
        for (index, b) in model.blocks.iter().enumerate() {
            let layer_budget = if (4..24).contains(&index) {
                step_sparse
            } else {
                edge_budget.min(step_sparse)
            };
            let hybrid = g.final_hybrid_every > 0
                && full_sparse_active
                && (4..24).contains(&index)
                && index % g.final_hybrid_every == 0;
            if g.final_hybrid_every > 0 {
                g.pool_active.set(hybrid);
            }
            g.sparse_layer_budget.set(layer_budget);
            g.sparse_active.set(layer_budget > 0. && !hybrid);
            if let Some(rect) = roi.filter(|_| i + 1 == steps && mlp_similarity.is_none()) {
                if index == merge_start {
                    g.finish(cmd)?;
                    let (map, reverse, mass, pos) = region_layout(h / 2, ww / 2, rect);
                    *merged_tokens = mass.len();
                    if *merged_tokens < m {
                        let small = work.region_view(g, &pos, &mass);
                        let map = g.data(bytes(&map));
                        let rev = g.data(bytes(&reverse));
                        let initial = g.alloc(*merged_tokens * D * 2);
                        cmd = g.q.new_command_buffer();
                        g.begin_pass(cmd);
                        g.dispatch(
                            cmd,
                            "region_merge_bf",
                            &[&work.x, &map, &small.x, &initial],
                            &[&[*merged_tokens as u32]],
                            size(*merged_tokens * D, 1),
                            256,
                            false,
                        );
                        g.finish(cmd)?;
                        *merged_peak = g.d.current_allocated_size();
                        reduced = Some((small, rev, initial));
                        cmd = g.q.new_command_buffer();
                        g.begin_pass(cmd);
                        eprintln!("final region merge: {m} -> {} tokens, blocks {merge_start}..{merge_end}", *merged_tokens);
                    } else {
                        cmd = g.q.new_command_buffer();
                        g.begin_pass(cmd);
                    }
                }
                if index == merge_end {
                    if let Some((small, rev, initial)) = reduced.take() {
                        g.dispatch(
                            cmd,
                            "region_restore_bf",
                            &[
                                &work.x,
                                &rev,
                                &small.x,
                                &initial,
                                small.region_mass.as_ref().unwrap(),
                            ],
                            &[&[m as u32]],
                            size(m * D, 1),
                            256,
                            false,
                        );
                        g.finish(cmd)?;
                        drop(small);
                        drop(rev);
                        drop(initial);
                        cmd = g.q.new_command_buffer();
                        g.begin_pass(cmd);
                    }
                }
            }
            if let Some(threshold) = mlp_similarity
                .filter(|_| i + 1 == steps && index >= merge_start && index < merge_end)
            {
                let rows =
                    work.adaptive_mlp(g, &mut cmd, b, h / 2, ww / 2, roi.unwrap(), threshold)?;
                mlp_rows_trace.push(rows);
            } else if let Some((small, _, _)) = &reduced {
                small.block(g, &mut cmd, b)?;
            } else {
                work.block(g, &mut cmd, b)?;
            }
            if !g.profile_active.get()
                && (index + 1) % block_chunk == 0
                && index + 1 < model.blocks.len()
            {
                g.finish(cmd)
                    .with_context(|| format!("step {}, blocks through {}", i + 1, index + 1))?;
                if block_chunk <= 2 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                cmd = g.q.new_command_buffer();
                g.begin_pass(cmd);
            }
        }
        g.linear(
            cmd,
            &work.emb,
            &model.final_mod.a,
            &work.mod1,
            1,
            256,
            D,
            true,
        );
        g.linear(
            cmd,
            &work.mod1,
            &model.final_mod.b,
            &work.mod2,
            1,
            2 * D,
            256,
            true,
        );
        g.dispatch(
            cmd,
            "add_bf",
            &[&work.mod2, &work.ada],
            &[&[(2 * D) as u32]],
            size(2 * D, 1),
            256,
            false,
        );
        g.dispatch(
            cmd,
            "layer_mod",
            &[&work.x, &work.mod2, &work.h],
            &[&[m as u32, D as u32], &[0]],
            size(m, 1),
            256,
            true,
        );
        g.linear(cmd, &work.h, &model.final_w, vel, m, 64, D, true);
        if predict_only {
            g.finish(cmd)?;
            return Ok(());
        }
        if let Some(neg) = negative_vel {
            if let Some([old, old_d, z]) = er {
                let c = sampler::coefficients(&sigmas[history_start..], i - history_start)
                    .map(f32::to_bits);
                g.dispatch(
                    cmd,
                    "er_sde_cfg_update",
                    &[latent, vel, neg, old, old_d, z],
                    &[
                        &[h as u32, ww as u32],
                        &c,
                        &[(i - history_start + 1).min(3) as u32],
                        &[guidance.to_bits()],
                    ],
                    size(n, 1),
                    256,
                    false,
                );
            } else {
                g.dispatch(
                    cmd,
                    "euler_cfg_update",
                    &[latent, vel, neg],
                    &[
                        &[h as u32, ww as u32],
                        &[(sigmas[i + 1] - sigmas[i]).to_bits(), guidance.to_bits()],
                    ],
                    size(n, 1),
                    256,
                    false,
                );
            }
        } else if let Some([old, old_d, z]) = er {
            let c = sampler::coefficients(&sigmas[history_start..], i - history_start)
                .map(f32::to_bits);
            g.dispatch(
                cmd,
                "er_sde_update",
                &[latent, vel, old, old_d, z],
                &[
                    &[h as u32, ww as u32],
                    &c,
                    &[(i - history_start + 1).min(3) as u32],
                ],
                size(n, 1),
                256,
                false,
            );
        } else {
            // Pass float dt bits through the generic 32-bit constant binding.
            g.dispatch(
                cmd,
                "euler_update",
                &[latent, vel],
                &[
                    &[h as u32, ww as u32],
                    &[(sigmas[i + 1] - sigmas[i]).to_bits()],
                ],
                size(n, 1),
                256,
                false,
            );
        }
        g.finish(cmd)?;
        Ok(())
    })
}
