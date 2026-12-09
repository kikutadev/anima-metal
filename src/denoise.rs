use super::*;

struct DenoiseRequest<'a> {
    checkpoint: &'a Path,
    context: &'a Path,
    width: usize,
    height: usize,
    steps: usize,
    seeds: Vec<u64>,
    output: &'a Path,
    noise_path: Option<&'a Path>,
}
impl<'a> DenoiseRequest<'a> {
    fn parse(args: &'a [String], batch: bool) -> Result<Self> {
        ensure!(args.len()==7||args.len()==8,"usage: anima-metal denoise CHECKPOINT CONTEXT_BF16 WIDTH HEIGHT STEPS SEED OUTPUT_F32 [NOISE_F32]");
        let (width, height, steps) = (args[2].parse()?, args[3].parse()?, args[4].parse()?);
        config::validate_dimensions(width, height, steps)?;
        let seeds = if batch {
            ensure!(args.len() == 7, "batch does not accept external noise");
            parse_seeds(&args[5])?
        } else {
            vec![args[5].parse()?]
        };
        let output = Path::new(&args[6]);
        if batch {
            ensure!(output.is_dir(), "batch latent directory must exist");
            for seed in &seeds {
                ensure!(
                    !output.join(format!("{seed}.f32")).exists(),
                    "latent output exists"
                );
            }
        }
        Ok(Self {
            checkpoint: Path::new(&args[0]),
            context: Path::new(&args[1]),
            width,
            height,
            steps,
            seeds,
            output,
            noise_path: args.get(7).map(Path::new),
        })
    }
}
fn read_external_noise(path: &Path, n: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    ensure!(
        file.metadata()?.len() == (n * 4) as u64,
        "noise size mismatch"
    );
    let data = fs::read(path)?;
    validate_noise(&data, n)?;
    Ok(data)
}
fn validate_noise(data: &[u8], n: usize) -> Result<()> {
    ensure!(data.len() == n * 4, "noise size mismatch");
    ensure!(
        data.chunks_exact(4)
            .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
        "nonfinite input noise"
    );
    Ok(())
}

#[cfg(test)]
mod input_tests {
    use super::*;
    #[test]
    fn invalid_external_noise_is_rejected_before_gpu() {
        assert!(validate_noise(&0f32.to_le_bytes(), 1).is_ok());
        assert!(validate_noise(&f32::NAN.to_le_bytes(), 1).is_err());
        assert!(validate_noise(&[0; 3], 1).is_err());
    }
    #[test]
    fn request_validates_dimensions_and_batch_before_gpu() -> Result<()> {
        let mut args: Vec<String> = [
            "dit",
            "context",
            "3072",
            "4096",
            "4",
            "52917",
            "output.f32",
            "noise.f32",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let r = DenoiseRequest::parse(&args, false)?;
        assert_eq!((r.width, r.height, r.steps), (3072, 4096, 4));
        assert_eq!(r.seeds, vec![52917]);
        assert!(r.noise_path.is_some());
        assert!(DenoiseRequest::parse(&args, true).is_err());
        args[2] = "4097".into();
        assert!(DenoiseRequest::parse(&args, false).is_err());
        Ok(())
    }
}

pub(crate) fn denoise(args: &[String], batch: bool) -> Result<()> {
    let DenoiseRequest {
        checkpoint,
        context,
        width,
        height,
        steps,
        seeds,
        output,
        noise_path,
    } = DenoiseRequest::parse(args, batch)?;
    let env = Environment::capture();
    let options = DenoiseOptions::parse(&env, width, height, steps, batch, noise_path.is_some())?;
    let backend = BackendOptions::parse(&env)?;
    options.validate_backend(&backend, width, height)?;
    let guidance = backend.guidance;
    if guidance > 1. {
        ensure!(backend.negative_context, "CFG>1 requires negative context");
        ensure!(
            options.cache_enabled
                && options.bits == 16
                && options.resolution.low_steps == 0
                && options.roi.is_none()
                && options.mlp_similarity.is_none()
                && options.mlp_energy == 0.
                && !options.mlp_sort
                && options.sparse_budget == 0.
                && options.budget == 0.
                && backend.pool_every == 0
                && backend.final_hybrid_every == 0
                && !options.final_half_pv
                && !backend.half_pv,
            "standard CFG requires fixed-grid dense exact inference with KV cache"
        );
    }
    let DenoiseOptions {
        resolution,
        refine,
        refine_anchor,
        roi,
        rope_reference,
        rope_spectral,
        mlp_similarity,
        merge_blocks,
        mlp_compact,
        mlp_sort,
        mlp_energy,
        final_half_pv,
        budget,
        sparse_budget,
        full_sparse_steps,
        cohesion,
        spatial,
        edge_budget,
        mid_sparse,
        pool_start,
        pool_steps,
        cache_enabled,
        bits,
        sampler,
        block_chunk,
        profile_first,
        profile_final,
        profile_self,
    } = options;
    let low_steps = resolution.low_steps;
    let mid = resolution.mid;
    let ratio = &resolution.ratio;
    let low_ratio = &resolution.low_ratio;
    let refine = refine.map(Refinement::load).transpose()?;
    let (h, ww) = (height / 8, width / 8);
    let m = h * ww / 4;
    let n = h * ww * 16;
    let external = noise_path
        .map(|path| read_external_noise(path, n))
        .transpose()?;
    let ctx = fs::read(context)?;
    ensure!(ctx.len() % 2048 == 0, "invalid context bytes");
    let s = ctx.len() / 2048;
    ensure!(s > 0 && s <= 4096, "invalid context length");
    let t0 = Instant::now();
    let mut g = Gpu::with_options("dit", backend)?;
    if mlp_energy > 0. || mlp_sort {
        let tile = if g.mlp_wide { 64 } else { 128 };
        let groups = m.div_ceil(tile);
        g.mlp_sparse = Some(MlpSparse {
            energy: g.alloc(groups * 256 * 4),
            mask: g.alloc(groups * 256),
            stats: g.data(bytes(&[0u32; 28 * 3])),
            budget: mlp_energy,
            tile,
            sorted: mlp_sort.then(|| MlpSort {
                scores: g.data(bytes(&vec![0f32; 28 * MLP])),
                order: g.alloc(28 * MLP * 4),
                up: g.alloc(D * MLP * 2),
                down: g.alloc(D * MLP * 2),
                compact: mlp_compact,
                counts: std::cell::RefCell::new([MLP; 28]),
                omitted: Default::default(),
            }),
        });
    }

    let (mh, mw) = resolution.middle_grid(h, ww);
    if sparse_budget > 0. {
        let nq = m / 8;
        let nk = m / 32;
        g.sparse = Some(SparseScratch {
            qm: g.alloc(H * nq * 128 * 2),
            km: g.alloc(H * nk * 128 * 2),
            qc: g.alloc(H * nq * 4),
            kc: g.alloc(H * nk * 4),
            mask: g.alloc(H * (nq / 8) * nk),
            stats: g.data(bytes(&[0u32; H * 2])),
            budget: sparse_budget,
            cohesion,
            spatial: spatial.then(|| {
                let (a, b) = spatial_order(h / 2, ww / 2);
                (g.data(bytes(&a)), g.data(bytes(&b)), ww / 16)
            }),
            edge_budget,
            mid_spatial: (mid_sparse > 0.).then(|| {
                let (a, b) = spatial_order(mh / 2, mw / 2);
                (g.data(bytes(&a)), g.data(bytes(&b)), mw / 16)
            }),
        });
    }
    g.pv_budget = budget;
    if budget > 0. {
        g.pv_stats = Some(g.data(bytes(&[0u32; H * 2])));
    }

    let map = unsafe { Mmap::map(&fs::File::open(checkpoint)?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let specs: Vec<(String, f32)> = if let Ok(raw) = env.var("ANIMA_LORAS") {
        serde_json::from_str(&raw)?
    } else if let Ok(path) = env.var("ANIMA_LORA") {
        vec![(
            path,
            env.var("ANIMA_LORA_SCALE")
                .unwrap_or_else(|_| "1".into())
                .parse()?,
        )]
    } else {
        Vec::new()
    };
    if !specs.is_empty() {
        g.lora = Some(lora::AdapterSet::load(&specs, &weights.st)?);
    }
    let (initial_h, initial_w) = resolution.grid(h, ww, 0);
    let initial_m = initial_h * initial_w / 4;
    let mut work = Work::allocate(&g, &ctx, initial_m, s)?;
    if g.final_hybrid_every > 0 && initial_m == m {
        work.pool = Some((
            g.alloc(m * D / 8),
            g.alloc(m * D / 8),
            width / 16,
            height / 16,
        ));
    }
    if g.pool_every > 0 {
        work.pool = Some((
            g.alloc(m * D / 2),
            g.alloc(m * D / 2),
            width / 16,
            height / 16,
        ));
    }
    let (c, sn) = rope_at_reference(initial_h / 2, initial_w / 2, rope_reference);
    work.cos = g.data(bytes(&c));
    work.sin = g.data(bytes(&sn));
    let stored = ctx
        .chunks_exact(2048)
        .rposition(|row| {
            row.chunks_exact(2)
                .any(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7fff != 0)
        })
        .map_or(1, |i| i + 1);
    let stored = stored.div_ceil(32).saturating_mul(32).min(s);
    let negative = if g.nag_enabled || guidance > 1. {
        ensure!(cache_enabled, "negative guidance requires cached text K/V");
        let raw = fs::read(env.var("ANIMA_NEG_CONTEXT")?)?;
        ensure!(
            raw.len() % 2048 == 0 && !raw.is_empty() && raw.len() / 2048 <= 4096,
            "invalid negative context"
        );
        let logical = raw.len() / 2048;
        let stored = raw
            .chunks_exact(2048)
            .rposition(|row| {
                row.chunks_exact(2)
                    .any(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7fff != 0)
            })
            .map_or(1, |i| i + 1)
            .div_ceil(32)
            .saturating_mul(32)
            .min(logical);
        Some(NegativeContext {
            buffer: g.fp16_from_bf16(&raw),
            logical,
            stored,
        })
    } else {
        None
    };
    let model = Denoiser::load(
        &g,
        &weights,
        &work,
        cache_enabled.then_some(stored),
        bits,
        negative.as_ref(),
    )?;
    let lora_report = g.lora.as_ref().map(|a| a.report()).transpose()?;
    g.lora = None;
    drop(weights);
    drop(map);
    let kv_weight_bytes = 28 * (2 * D * 1024 * 2 + 128 * 2);
    let kv_cache_bytes = 28 * 2 * stored * D * 2;
    let mut latent = g.alloc(n * 4);
    let er =
        (sampler == SamplerKind::ErSde).then(|| [g.alloc(n * 4), g.alloc(n * 4), g.alloc(n * 4)]);
    let patch = g.alloc(m * 68 * 2);
    let vel = g.alloc(m * 64 * 2);
    let cfg_vel = (guidance > 1.).then(|| g.alloc(m * 64 * 2));
    let te = g.alloc(D * 2);
    let th = g.alloc(D * 2);
    let setup = t0.elapsed().as_secs_f64();
    let batch_start = Instant::now();
    let mut reports = Vec::with_capacity(seeds.len());
    for (index, seed) in seeds.into_iter().enumerate() {
        if low_steps > 0 && index > 0 {
            drop(work);
            work = Work::allocate(&g, &ctx, initial_m, s)?;
            let (co, si) = rope_at_reference(initial_h / 2, initial_w / 2, rope_reference);
            work.cos = g.data(bytes(&co));
            work.sin = g.data(bytes(&si));
        }
        if batch {
            eprintln!("image {}: seed {}", index + 1, seed);
        }
        let init_start = Instant::now();
        initialize_latent(
            &g,
            &latent,
            refine.as_ref(),
            external.as_deref(),
            seed,
            h,
            ww,
            initial_m,
        )?;
        let init_seconds = init_start.elapsed().as_secs_f64();
        let mut trace = Vec::new();
        let mut first_profile = None;
        let mut final_profile = None;
        reset_image_metrics(&g);
        let t1 = Instant::now();
        let mut sigmas = sampler.schedule(steps, refine.as_ref().map(|r| r.strength));
        let mut peak = g.d.current_allocated_size();
        let mut history_start = 0usize;
        let mut step_stats = denoise_step::StepStats::default();
        for i in 0..steps {
            g.pv_active.set(budget > 0. && i + 1 == steps);
            g.mlp_sparse_active
                .set(g.mlp_sparse.is_some() && i + 1 == steps);
            g.mlp_calibrate.set(mlp_sort && i + 2 == steps);
            let full_sparse_active = i >= steps - full_sparse_steps;
            let step_sparse = if full_sparse_active {
                sparse_budget
            } else if mid && i == low_steps {
                mid_sparse
            } else {
                0.
            };
            g.sparse_active.set(step_sparse > 0.);
            if let Some(ss) = g.sparse.as_ref() {
                unsafe {
                    std::ptr::write_bytes(ss.stats.contents().cast::<u32>(), 0, H * 2);
                }
            }

            if final_half_pv {
                g.half_pv = i + 1 == steps;
            }
            let step = Instant::now();
            if mlp_sort && i + 1 == steps {
                let sort = g.mlp_sparse.as_ref().unwrap().sorted.as_ref().unwrap();
                let scores = unsafe {
                    std::slice::from_raw_parts(sort.scores.contents().cast::<f32>(), 28 * MLP)
                };
                let order = unsafe {
                    std::slice::from_raw_parts_mut(sort.order.contents().cast::<u32>(), 28 * MLP)
                };
                for (block, (out, sc)) in order
                    .chunks_exact_mut(MLP)
                    .zip(scores.chunks_exact(MLP))
                    .enumerate()
                {
                    for (i, v) in out.iter_mut().enumerate() {
                        *v = i as u32;
                    }
                    out.sort_unstable_by(|a, b| {
                        sc[*a as usize].total_cmp(&sc[*b as usize]).then(a.cmp(b))
                    });
                    let total = sc.iter().map(|&v| v as f64).sum::<f64>();
                    let mut dropped = 0.;
                    let mut n = 0;
                    if sort.compact && total.is_finite() && total > 0. {
                        for group in out.chunks_exact(64).take(MLP / 64 - 1) {
                            let e = group.iter().map(|&i| sc[i as usize] as f64).sum::<f64>();
                            if dropped + e > mlp_energy as f64 * total {
                                break;
                            }
                            dropped += e;
                            n += 64;
                        }
                    }
                    sort.counts.borrow_mut()[block] = MLP - n;
                    sort.omitted.borrow_mut()[block] = if total > 0. {
                        (dropped / total) as f32
                    } else {
                        0.
                    };
                }
            }
            let gpu_before = g.gpu_ms.get();
            let (hh, w) = resolution.grid(h, ww, i);
            let nn = hh * w * 16;
            let mm = hh * w / 4;
            if let Some(transition) = resolution.transition(i) {
                let sigma = sigmas[i];
                let z = noise(
                    seed ^ 0x50524f4752455353 ^ if mid { i as u64 } else { 0 },
                    nn,
                );
                let z = g.data(bytes(&z));
                let lifted = g.alloc(nn * 4);
                let alpha = objc::rc::autoreleasepool(|| -> Result<f32> {
                    let c = g.q.new_command_buffer();
                    let alpha = if let GridTransition::Dct { a, b } = transition {
                        let p = lift_matrices(a, b, sigma);
                        let words = p.map(f32::to_bits);
                        g.dispatch(
                            c,
                            "progressive_dct_lift",
                            &[&latent, &z, &lifted],
                            &[&[hh as u32, w as u32, a as u32, b as u32], &words],
                            size(nn, 1),
                            256,
                            false,
                        );
                        p[129]
                    } else {
                        let beta = 1. / (1. + sigma);
                        let alpha = 2. * sigma * beta;
                        g.dispatch(
                            c,
                            "progressive_lift",
                            &[&latent, &z, &lifted],
                            &[&[hh as u32, w as u32], &[beta.to_bits(), alpha.to_bits()]],
                            size(nn, 1),
                            256,
                            false,
                        );
                        alpha
                    };
                    g.finish(c)?;
                    Ok(alpha)
                })?;
                latent = lifted;
                sigmas[i] = alpha;
                history_start = i;
                drop(work);
                work = Work::allocate(&g, &ctx, mm, s)?;
                if g.final_hybrid_every > 0 && mm == m {
                    work.pool = Some((
                        g.alloc(m * D / 8),
                        g.alloc(m * D / 8),
                        width / 16,
                        height / 16,
                    ));
                }
                let (co, si) = rope_at_reference(hh / 2, w / 2, rope_reference);
                work.cos = g.data(bytes(&co));
                work.sin = g.data(bytes(&si));
                eprintln!("progressive lift: {sigma} -> {alpha}, {}x{}", w * 8, hh * 8);
            }
            let (h, ww, m, n) = (hh, w, mm, nn);
            if rope_spectral && (h * 8) * (ww * 8) > rope_reference * rope_reference {
                let (co, si) = rope_at_sigma(h / 2, ww / 2, rope_reference, sigmas[i]);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        co.as_ptr(),
                        work.cos.contents().cast::<f32>(),
                        co.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        si.as_ptr(),
                        work.sin.contents().cast::<f32>(),
                        si.len(),
                    );
                }
            }
            g.profile_active
                .set((i == 0 && profile_first) || (i + 1 == steps && profile_final));
            if g.profile_active.get() {
                *g.profile_ms.borrow_mut() = [0.; 3];
                *g.self_profile.borrow_mut() = [0.; 4];
            }
            g.nag_active.set(g.nag_enabled && i < g.nag.steps);
            g.pool_active.set(
                g.pool_every > 0 && i >= pool_start && i < pool_start + pool_steps && i + 1 < steps,
            );
            if let Some([_, _, z]) = &er {
                if sigmas[i + 1] != 0.0 {
                    let values = noise(
                        seed ^ 0xA41A ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15),
                        n,
                    );
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            values.as_ptr(),
                            z.contents().cast::<f32>(),
                            n,
                        );
                    }
                } else {
                    unsafe {
                        std::ptr::write_bytes(z.contents().cast::<f32>(), 0, n);
                    }
                }
            }
            let policy = denoise_step::StepPolicy {
                h,
                ww,
                i,
                steps,
                sigmas: &sigmas,
                history_start,
                merge_blocks,
                step_sparse,
                edge_budget,
                full_sparse_active,
                roi,
                mlp_similarity,
                block_chunk,
            };
            if let Some(negative_vel) = &cfg_vel {
                g.cfg_negative.set(true);
                denoise_step::execute(
                    &g,
                    &model,
                    &work,
                    denoise_step::StepBuffers {
                        latent: &latent,
                        patch: &patch,
                        vel: negative_vel,
                        te: &te,
                        th: &th,
                        er: None,
                        negative_vel: None,
                        guidance,
                        predict_only: true,
                    },
                    policy,
                    &mut step_stats,
                )?;
                g.cfg_negative.set(false);
            }
            denoise_step::execute(
                &g,
                &model,
                &work,
                denoise_step::StepBuffers {
                    latent: &latent,
                    patch: &patch,
                    vel: &vel,
                    te: &te,
                    th: &th,
                    er: er.as_ref(),
                    negative_vel: cfg_vel.as_ref(),
                    guidance,
                    predict_only: false,
                },
                policy,
                &mut step_stats,
            )?;
            if i + 1 == steps && refine_anchor > 0. {
                let r = refine.as_ref().unwrap();
                anchor::apply(&g, &r.raw, &latent, r.width, r.height, refine_anchor)?;
            }
            peak = peak
                .max(g.d.current_allocated_size())
                .max(step_stats.merged_peak);
            let out = unsafe { std::slice::from_raw_parts(latent.contents().cast::<f32>(), n) };
            ensure!(out.iter().all(|x| x.is_finite()), "nonfinite latent");
            let rms = (out.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / n as f64).sqrt();
            let mut row = json!({"step":i+1,"width":ww*8,"height":h*8,"sigma":sigmas[i],"seconds":step.elapsed().as_secs_f64(),"gpu_command_ms":g.gpu_ms.get()-gpu_before,"latent_rms":rms,"metal_allocated_bytes":g.d.current_allocated_size()});
            row["latent_structure"] = metrics::latent_structure(out, h, ww)?;
            if step_sparse > 0. {
                let ss = g.sparse.as_ref().unwrap();
                let counts =
                    unsafe { std::slice::from_raw_parts(ss.stats.contents().cast::<u32>(), H * 2) };
                let total = 28u64 * H as u64 * (m / 8) as u64 * (m / 32) as u64;
                row["sparse"] = json!({"budget":step_sparse,"skipped_fraction":counts[..H].iter().map(|&v|v as u64).sum::<u64>() as f64/total as f64});
            }
            eprintln!("{}", row);
            trace.push(row);
            if g.profile_active.get() {
                if i == 0 {
                    first_profile = Some(*g.profile_ms.borrow());
                }
                if i + 1 == steps {
                    final_profile = Some(*g.profile_ms.borrow());
                }
            }
        }
        let seconds = t1.elapsed().as_secs_f64();
        let out = unsafe { std::slice::from_raw_parts(latent.contents().cast::<u8>(), n * 4) };
        let path = if batch {
            output.join(format!("{seed}.f32"))
        } else {
            output.to_path_buf()
        };
        fs::write(path, out)?;
        let mut report = json!({"width":width,"height":height,"steps":steps,"seed":seed,"context_tokens":s,"noise_source":if external.is_some(){"external fixed reference noise"}else{"native splitmix64 box-muller"},"setup_seconds":if index==0{setup}else{0.0},"denoise_seconds":seconds,"observed_metal_allocated_bytes":peak,"sampler":sampler.as_str(),"lora":lora_report,"mlp_bits":bits,"mlp_int4_protected_blocks":if bits==4{vec![0,1,26,27]}else{vec![]},"mlp_rows":work.mlp_rows,"mlp_workspace_bytes":work.mlp_rows*MLP*2,"block_chunk":block_chunk,"self_attention_pv":if final_half_pv{"final-step fp16 operands, fp32 accumulation"}else if g.half_pv{"fp16"}else{"fp32"},"fused_gelu":g.fuse_gelu,"fused_residual":g.fuse_residual,"direct_attention":g.direct_attention,"shape_quant":g.shape_quant,"direct_v":g.direct_v,"self_attention_simdgroups":if g.direct_attention&&(!g.half_pv||g.wide_attention){g.attention_groups}else{4},"large_mlp_tiles":g.large_tiles,"nag":negative.as_ref().filter(|_| guidance == 1.).map(|n|json!({"scale":g.nag.scale,"tau":g.nag.tau,"alpha":g.nag.alpha,"steps":g.nag.steps.min(steps),"logical_tokens":n.logical,"stored_tokens":n.stored,"cache_bytes":28*2*n.stored*D*2})),"pool_every":g.pool_every,"pool_local_rows":g.pool_local,"pool_start":pool_start,"pool_steps":if g.pool_every>0{pool_steps.min(steps.saturating_sub(1).saturating_sub(pool_start))}else{0},"pool_layers":(2..26).filter(|i|g.pool_every>0&&i%g.pool_every==0).count(),"pool_workspace_bytes":if g.final_hybrid_every>0{m*D/4}else if work.pool.is_some(){m*D}else{0},"attention_head_chunk":g.attention_head_chunk,"wide_attention":g.wide_attention&&g.attention_groups==8&&g.direct_attention,"reuse_encoder":g.reuse_encoder,"execution_metrics":g.metrics(),"kv_cache":{"enabled":cache_enabled,"stored_tokens":if cache_enabled{stored}else{s},"logical_tokens":s,"replaced_weight_bytes":if cache_enabled{kv_weight_bytes}else{0},"stored_cache_bytes":if cache_enabled{kv_cache_bytes}else{0}},"memory":memory_report(),"trace":trace});
        report["cfg"] = json!(guidance);
        report["profile_first_step_gpu_ms"] = json!(first_profile);
        report["profile_final_step_gpu_ms"] = json!(final_profile);
        report["profile_self_gpu_ms"] = json!(if profile_self {
            Some(*g.self_profile.borrow())
        } else {
            None
        });
        report["refine_anchor"] = json!(refine_anchor);
        report["refine"]=json!(refine.as_ref().map(|r|json!({"source_width":r.width,"source_height":r.height,"strength":r.strength,"initialization_seconds":init_seconds})));
        report["final_hybrid"] = json!({"every":g.final_hybrid_every,"radius":g.final_hybrid_radius,"layers":(4..24).filter(|i|g.final_hybrid_every>0&&i%g.final_hybrid_every==0).count(),"workspace_bytes":if g.final_hybrid_every>0{m*D/4}else{0}});
        report["full_sparse_steps"] = json!(full_sparse_steps);
        report["mid_sparse_budget"] = json!(mid_sparse);
        report["rope_reference"] = json!(rope_reference);
        report["rope_spectral"] = json!(rope_spectral);
        report["qkv_tile"] = json!(g.qkv_tile);
        report["final_mlp_energy"]=json!(g.mlp_sparse.as_ref().map(|ms|{
            let v=unsafe{std::slice::from_raw_parts(ms.stats.contents().cast::<u32>(),28*3)};
            let (skipped,total)=(v.chunks_exact(3).map(|r|r[0] as u64).sum::<u64>(),v.chunks_exact(3).map(|r|r[1] as u64).sum::<u64>());
            json!({"budget":ms.budget,"sorted":ms.sorted.is_some(),"compact":ms.sorted.as_ref().is_some_and(|s|s.compact),"compact_channels":ms.sorted.as_ref().map(|s|*s.counts.borrow()),"calibration_omitted_energy":ms.sorted.as_ref().map(|s|*s.omitted.borrow()),"rows_per_tile":ms.tile,"skipped_tiles":skipped,"total_tiles":total,"skipped_fraction":skipped as f64/total.max(1) as f64,"max_omitted_energy_fraction":v.chunks_exact(3).map(|r|f32::from_bits(r[2])).fold(0.,f32::max),"per_block":v.chunks_exact(3).map(|r|json!({"skipped":r[0],"total":r[1],"max_energy":f32::from_bits(r[2])})).collect::<Vec<_>>()})
        }));
        report["final_sparse"]=json!(g.sparse.as_ref().map(|ss|{
            let counts=unsafe{std::slice::from_raw_parts(ss.stats.contents().cast::<u32>(),H*2)};
            let total=28u64*H as u64*(m/8) as u64*(m/32) as u64;
            let skipped=counts[..H].iter().map(|&v|v as u64).sum::<u64>();
            let empty=counts[H..].iter().map(|&v|v as u64).sum::<u64>();
            json!({"coarse_budget":ss.budget,"edge_budget":ss.edge_budget,"spatial":ss.spatial.is_some(),"cohesion":ss.cohesion,"skipped_blocks":skipped,"total_blocks":total,"skipped_fraction":skipped as f64/total as f64,"per_head":&counts[..H],"fully_skipped_group_tiles":empty,"fully_skipped_group_fraction":empty as f64/(total/8) as f64,"mask_bytes":ss.mask.length()})
        }));
        report["final_half_pv"] = json!(final_half_pv);
        report["final_pv_budget"]=json!(g.pv_stats.as_ref().map(|stats|{
            let counts=unsafe{std::slice::from_raw_parts(stats.contents().cast::<u32>(),H*2)};
            let total=28u64*m.div_ceil(64) as u64*8*m.div_ceil(32) as u64*4;
            let skipped=(0..H).map(|h|counts[h*2] as u64).sum::<u64>();
            let worst=(0..H).map(|h|f32::from_bits(counts[h*2+1])).fold(0.,f32::max);
            json!({"budget":budget,"skipped_pv_fragments":skipped,"total_pv_fragments":total*H as u64,"skipped_fraction":skipped as f64/(total*H as u64) as f64,"max_omitted_mass_fraction":worst,"per_head":(0..H).map(|h|json!({"skipped":counts[2*h],"max_mass":f32::from_bits(counts[2*h+1])})).collect::<Vec<_>>()})
        }));

        report["progressive_low_steps"] = json!(low_steps);
        report["progressive_mid"] = json!(mid);
        report["progressive_low_ratio"] = json!(if low_steps > 0 {
            Some(low_ratio.as_str())
        } else {
            None
        });
        report["final_mlp_merge"]=json!(mlp_similarity.map(|threshold|json!({"threshold":threshold,"rows":step_stats.mlp_rows_trace,"full_tokens":m,"blocks":merge_blocks,"roi":roi})));
        report["final_region_merge"]=json!(roi.filter(|_|mlp_similarity.is_none()).map(|r|json!({"roi":r,"blocks":merge_blocks,"tokens":step_stats.merged_tokens,"full_tokens":m,"metal_allocated_bytes_at_merge":step_stats.merged_peak,"workspace":"shared-scratch"})));
        report["progressive_mid_ratio"] = json!(if mid { Some(ratio.as_str()) } else { None });
        report["progressive_workspace"] = json!(if low_steps > 0 {
            "resize-at-transition"
        } else {
            "full"
        });
        report["wide_mlp_tiles"] = json!(g.mlp_wide);
        report["quant_adaptive"] = json!(g.quant_adaptive);
        report["quant_scratch_bytes"] =
            json!(g.quant_scratch.borrow().as_ref().map_or(0, |b| b.length()));
        reports.push(report);
    }
    if batch {
        println!(
            "{}",
            json!({"mode":"sequential-resident","setup_seconds":setup,"sampling_and_save_seconds":batch_start.elapsed().as_secs_f64(),"memory":memory_report(),"images":reports})
        );
    } else {
        println!("{}", reports.remove(0));
    }
    Ok(())
}

fn initialize_latent(
    g: &Gpu,
    latent: &Buffer,
    refine: Option<&config::LoadedRefinement>,
    external: Option<&[u8]>,
    seed: u64,
    h: usize,
    ww: usize,
    initial_m: usize,
) -> Result<()> {
    let n = h * ww * 16;
    if let Some(r) = refine {
        let (sw, sh, strength, raw) = (r.width, r.height, r.strength, &r.raw);
        let src = g.data(raw);
        let values = noise(seed, n);
        let z = g.data(bytes(&values));
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "refine_latent",
            &[&src, &z, latent],
            &[
                &[(sw / 8) as u32, (sh / 8) as u32, ww as u32, h as u32],
                &[strength.to_bits()],
            ],
            size(n, 1),
            256,
            false,
        );
        g.finish(c)?;
    } else {
        let generated;
        let initial = if let Some(v) = external {
            v
        } else {
            generated = noise(seed, initial_m * 64);
            bytes(&generated)
        };
        ensure!(
            initial.len() <= latent.length() as usize,
            "initial latent exceeds buffer"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                initial.as_ptr(),
                latent.contents().cast::<u8>(),
                initial.len(),
            );
        }
    }
    Ok(())
}

fn reset_image_metrics(g: &Gpu) {
    g.reset_metrics();
    if let Some(ms) = g.mlp_sparse.as_ref() {
        unsafe {
            std::ptr::write_bytes(ms.stats.contents().cast::<u32>(), 0, 28 * 3);
        }
        if let Some(sort) = ms.sorted.as_ref() {
            unsafe {
                std::ptr::write_bytes(sort.scores.contents().cast::<f32>(), 0, 28 * MLP);
            }
        }
    }
    if let Some(ss) = g.sparse.as_ref() {
        unsafe {
            std::ptr::write_bytes(ss.stats.contents().cast::<u32>(), 0, H * 2);
        }
    }
    if let Some(stats) = g.pv_stats.as_ref() {
        unsafe {
            std::ptr::write_bytes(stats.contents().cast::<u32>(), 0, H * 2);
        }
    }
    *g.profile_ms.borrow_mut() = [0.; 3];
}
