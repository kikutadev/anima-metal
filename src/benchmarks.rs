use super::*;

pub(crate) fn compare(out: &[u16], reference: &[u16]) -> Result<Value> {
    ensure!(out.len() == reference.len(), "comparison shape");
    let (mut a, mut sq, mut norm, mut max, mut eq) = (0f64, 0f64, 0f64, 0f64, 0usize);
    for (&u, &v) in out.iter().zip(reference) {
        let x = bf16::from_bits(u).to_f32() as f64;
        let y = bf16::from_bits(v).to_f32() as f64;
        ensure!(x.is_finite() && y.is_finite(), "nonfinite");
        let d = (x - y).abs();
        a += d;
        sq += d * d;
        norm += y * y;
        max = max.max(d);
        eq += usize::from(u == v);
    }
    Ok(
        json!({"mae":a/out.len()as f64,"relative_rmse":(sq/norm.max(1e-20)).sqrt(),"max_abs_diff":max,"equal_fraction":eq as f64/out.len()as f64}),
    )
}
pub(crate) fn qkv_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal qkv-bench CHECKPOINT");
    let g = Gpu::new_for("dit")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let w = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let a = Attn::load(&g, &w, "blocks.0.self_attn", D)?;
    let Kv::Weights { k, v, nk } = &a.kv else {
        unreachable!()
    };
    let m = 16384usize;
    let input: Vec<u16> = noise(42, m * D)
        .into_iter()
        .map(|x| f16::from_f32(x).to_bits())
        .collect();
    let x = g.data(bytes(&input));
    drop(input);
    let (co, si) = rope(128, 128);
    let co = g.data(bytes(&co));
    let si = g.data(bytes(&si));
    let (mp, rev) = spatial_order(128, 128);
    let mp = g.data(bytes(&mp));
    let rev = g.data(bytes(&rev));
    let q = g.alloc(m * D * 2);
    let kk = g.alloc(m * D * 2);
    let vv = g.alloc(m * D * 2);
    let tmp = g.alloc(m * D * 2);
    let mut times = [vec![], vec![], vec![], vec![]];
    let mut exact = [true; 4];
    let mut reference = Vec::<u16>::new();
    for round in 0..5 {
        for off in 0..4 {
            let i = (round + off) % 4;
            g.reset_metrics();
            objc::rc::autoreleasepool(|| -> Result<()> {
                let c = g.q.new_command_buffer();
                g.begin_pass(c);
                let shape = [m as u32, 1];
                if i == 0 {
                    let sh = [m as u32, H as u32, m as u32];
                    for (w, norm, out) in [(&a.q, &a.nq, &q), (k, nk, &kk)] {
                        g.linear(c, &x, w, &tmp, m, D, D, false);
                        g.dispatch(
                            c,
                            "norm_heads_spatial",
                            &[&tmp, norm, &co, &si, out, &mp],
                            &[&sh, &[1]],
                            size(m * H, 1),
                            32,
                            true,
                        );
                    }
                    g.dispatch(
                        c,
                        "gemm_half_head_spatial",
                        &[&x, v, &vv, &mp],
                        &[&[m as u32, D as u32, D as u32]],
                        size(D / 64, m / 64),
                        128,
                        true,
                    );
                } else {
                    if i == 3 {
                        for (w, out) in [(&a.q, &q), (k, &kk), (v, &vv)] {
                            g.dispatch(
                                c,
                                "gemm_half_head_large",
                                &[&x, w, out, &mp],
                                &[&[m as u32, D as u32, D as u32], &[1]],
                                size(D / 64, m / 128),
                                256,
                                true,
                            );
                        }
                    } else {
                        let tile = if i == 1 { 32 } else { 64 };
                        g.dispatch(
                            c,
                            if i == 1 { "gemm_qkv_32" } else { "gemm_qkv_64" },
                            &[&x, &a.q, k, v, &q, &kk, &vv, &mp],
                            &[&shape],
                            size(D / tile, m / 64),
                            if i == 1 { 192 } else { 384 },
                            true,
                        );
                    }
                    g.dispatch(
                        c,
                        "qk_norm_inplace",
                        &[&q, &kk, &a.nq, nk, &co, &si, &rev],
                        &[&shape],
                        size(m * H, 2),
                        32,
                        true,
                    );
                }
                g.finish(c)?;
                Ok(())
            })?;
            for (j, b) in [&q, &kk, &vv].into_iter().enumerate() {
                let out = unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * D) };
                if round == 0 && i == 0 {
                    reference.extend_from_slice(out);
                } else {
                    exact[i] &= reference[j * m * D..(j + 1) * m * D] == *out;
                }
            }
            if round > 0 {
                times[i].push(g.gpu_ms.get());
            }
        }
    }
    let rows:Vec<_>=times.iter_mut().enumerate().map(|(i,t)|{
        t.sort_by(f64::total_cmp);
        json!({"mode":([0,32,64,128][i]),"gpu_ms":t,"median_gpu_ms":(t[1]+t[2])*0.5,"exact":exact[i]})
    }).collect();
    println!(
        "{}",
        json!({"device":g.d.name(),"tokens":m,"input":"deterministic synthetic FP16, real base block0 weights, spatial order","runs":rows})
    );
    ensure!(exact.iter().all(|&x| x), "QKV mismatch");
    Ok(())
}
// Real model matrices, deterministic FP16 inputs, paired kernel timings.
pub(crate) fn gemm_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal gemm-bench CHECKPOINT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let w = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let variants = [
        "gemm_half",
        "gemm_half_wide32",
        "gemm_half_ping32",
        "gemm_half_ping16",
        "gemm_half_wide64",
    ];
    let m = 5120;
    let mut results = vec![];
    for (name, n, k) in [
        ("self_attn.q_proj", D, D),
        ("cross_attn.k_proj", D, 1024),
        ("mlp.layer1", MLP, D),
        ("mlp.layer2", D, MLP),
    ] {
        let rows = if name == "cross_attn.k_proj" { 512 } else { m };
        let v: Vec<u16> = noise(42, rows * k)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let x = g.data(bytes(&v));
        drop(v);
        let w = w.get(&g, &format!("blocks.0.{name}.weight"), &[n, k], true)?;
        let y = g.alloc(rows * n * 2);
        let mut times = vec![vec![]; variants.len()];
        let mut equal = vec![true; variants.len()];
        let mut reference = vec![];
        for round in 0..4 {
            for offset in 0..variants.len() {
                let i = (offset + round) % variants.len();
                let t = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let c = g.q.new_command_buffer();
                    g.dispatch(
                        c,
                        variants[i],
                        &[&x, &w, &y],
                        &[&[rows as u32, n as u32, k as u32]],
                        size(n.div_ceil(64), rows.div_ceil(64)),
                        128,
                        true,
                    );
                    g.finish(c)
                })?;
                let b = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), rows * n) };
                if round == 0 && i == 0 {
                    reference = b.to_vec();
                }
                equal[i] &= reference == b;
                if round > 0 {
                    times[i].push(t);
                }
            }
        }
        let variants: Vec<_> = variants
            .iter()
            .enumerate()
            .map(|(i, name)| {
                times[i].sort_by(f64::total_cmp);
                json!({"kernel":name,"median_ms":times[i][1],"times_ms":times[i],"exact":equal[i]})
            })
            .collect();
        results.push(json!({"projection":name,"m":rows,"n":n,"k":k,"variants":variants}));
    }
    println!("{}", json!({"gpu":g.d.name(),"results":results}));
    Ok(())
}
// Paired measurements isolate the changed kernels; the inputs are deterministic
// FP16 test data and actual block-0 weights, not generated image activations.
pub(crate) fn fusion_bench(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 1,
        "usage: anima-metal fusion-bench CHECKPOINT"
    );
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let w = weights.get(&g, "blocks.0.mlp.layer1.weight", &[MLP, D], true)?;
    let lut = g.data(bytes(&gelu_lut()));
    let mut report = Vec::new();
    for (width, height) in [(768usize, 960usize), (1024, 1280)] {
        let m = width * height / 256;
        let x: Vec<u16> = noise(42, m * D)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let x = g.data(bytes(&x));
        let a = g.alloc(m * MLP * 2);
        let b = g.alloc(m * MLP * 2);
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..5 {
            for offset in 0..2 {
                let mode = (round + offset) % 2;
                let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let cmd = g.q.new_command_buffer();
                    let shape = [m as u32, MLP as u32, D as u32];
                    let grid = size(MLP.div_ceil(64), m.div_ceil(64));
                    if mode == 0 {
                        g.dispatch(
                            cmd,
                            "gemm_half_wide32",
                            &[&x, &w, &a],
                            &[&shape],
                            grid,
                            128,
                            true,
                        );
                        g.dispatch(
                            cmd,
                            "gelu_half",
                            &[&a, &lut],
                            &[&[(m * MLP) as u32]],
                            size(m * MLP, 1),
                            256,
                            false,
                        );
                    } else {
                        g.dispatch(
                            cmd,
                            "gemm_half_gelu",
                            &[&x, &w, &b, &lut],
                            &[&shape],
                            grid,
                            128,
                            true,
                        );
                    }
                    g.finish(cmd)
                })?;
                if round > 0 {
                    times[mode].push(ms);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let a = unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * MLP) };
        let b = unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * MLP) };
        let exact = a == b;
        ensure!(exact, "fused GELU mismatch");
        let mut attention_times = [Vec::new(), Vec::new()];
        let data = |seed| -> Buffer {
            let v: Vec<u16> = noise(seed, m * D)
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let (q, k, v) = (data(13), data(14), data(15));
        let y = [g.alloc(m * D * 2), g.alloc(m * D * 2)];
        for round in 0..5 {
            for offset in 0..2 {
                let mode = (round + offset) % 2;
                let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let cmd = g.q.new_command_buffer();
                    g.dispatch(
                        cmd,
                        if mode == 0 {
                            "attention_shared"
                        } else {
                            "attention_half_pv"
                        },
                        &[&q, &k, &v, &y[mode]],
                        &[&[m as u32, H as u32, m as u32], &[m as u32]],
                        size(m.div_ceil(32), H),
                        128,
                        true,
                    );
                    g.finish(cmd)
                })?;
                if round > 0 {
                    attention_times[mode].push(ms);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let a = unsafe { std::slice::from_raw_parts(y[0].contents().cast::<u16>(), m * D) };
        let b = unsafe { std::slice::from_raw_parts(y[1].contents().cast::<u16>(), m * D) };
        let (mut norm, mut sq) = (0f64, 0f64);
        for (&a, &b) in a.iter().zip(b) {
            let a = f16::from_bits(a).to_f32() as f64;
            let b = f16::from_bits(b).to_f32() as f64;
            ensure!(a.is_finite() && b.is_finite(), "nonfinite");
            norm += a * a;
            sq += (a - b) * (a - b);
        }
        let summary = |mut times: Vec<f64>| {
            times.sort_by(f64::total_cmp);
            json!({"median_ms":(times[1]+times[2])/2.,"times_ms":times})
        };
        let row = json!({"width":width,"height":height,"tokens":m,"gelu":{"separate":summary(times[0].clone()),"fused":summary(times[1].clone()),"exact":exact},"attention":{"fp32_pv":summary(attention_times[0].clone()),"fp16_pv":summary(attention_times[1].clone()),"relative_rmse":(sq/norm.max(1e-20)).sqrt()}});
        eprintln!("{row}");
        report.push(row);
    }
    println!("{}", json!({"gpu":g.d.name(),"runs":report}));
    Ok(())
}
pub(crate) fn load_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal load-bench DIT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let st = SafeTensors::deserialize(&map)?;
    let t = st.tensor("model.diffusion_model.blocks.0.mlp.layer1.weight")?;
    ensure!(t.dtype() == Dtype::BF16, "expected BF16 weights");
    let source = t.data();
    let mut reference = Vec::new();
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..6 {
        for offset in 0..2 {
            let mode = (round + offset) % 2;
            let start = Instant::now();
            let b = if mode == 0 {
                g.data(bytes(&half_words(source)))
            } else {
                g.fp16_from_bf16(source)
            };
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let out =
                unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), source.len() / 2) };
            if reference.is_empty() {
                reference = out.to_vec()
            } else {
                ensure!(reference == out, "converted weight mismatch");
            }
            if round > 0 {
                times[mode].push(ms);
            }
        }
    }
    for t in &mut times {
        t.sort_by(f64::total_cmp);
    }
    println!(
        "{}",
        json!({"source_bytes":source.len(),"exact":true,"staged_ms":times[0],"direct_ms":times[1],"staged_median_ms":times[0][2],"direct_median_ms":times[1][2]})
    );
    Ok(())
}
// Same real weights, FP16 activations, epilogue, tile geometry and command queue.
// Warm-up each variant and rotate order. Include unpack time, exclude weight loading.
pub(crate) fn quant_projection_bench(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 1,
        "usage: anima-metal quant-projection-bench DIT"
    );
    let mut options = BackendOptions::from_env()?;
    options.large_tiles = true;
    options.reuse_encoder = true;
    options.mlp_wide = false;
    let g = Gpu::with_options("quant-projection-bench", options)?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let scratch = g.alloc(MLP * D * 2);
    let lut = g.data(bytes(&gelu_lut()));
    let mut reports = vec![];
    for m in [2880usize, 5120, 4096] {
        for (name, n, k, residual) in [("mlp.layer1", MLP, D, false), ("mlp.layer2", D, MLP, true)]
        {
            let key = format!("blocks.2.{name}.weight");
            let input: Vec<u16> = noise(42, m * k)
                .into_iter()
                .map(|v| f16::from_f32(v * 0.125).to_bits())
                .collect();
            let x = g.data(bytes(&input));
            drop(input);
            let w = [
                MlpWeight::load(&g, &weights, &key, n, k, 16)?,
                MlpWeight::load(&g, &weights, &key, n, k, 8)?,
                MlpWeight::load(&g, &weights, &key, n, k, 4)?,
            ];
            let output = g.alloc(m * n * 2);
            let initial = g.data(bytes(&vec![bf16::from_f32(0.125).to_bits(); m * n]));
            let mut modv = vec![0u16; 3 * n];
            modv[2 * n..].fill(bf16::from_f32(0.5).to_bits());
            let modb = g.data(bytes(&modv));
            let ep = if residual { &modb } else { &lut };
            let large = m >= 4096;
            let shape = [m as u32, n as u32, k as u32];
            let grid = size(n.div_ceil(64), m.div_ceil(if large { 128 } else { 64 }));
            let threads = if large { 256 } else { 128 };
            let dense_name = match (residual, large) {
                (false, false) => "gemm_half_gelu",
                (false, true) => "gemm_half_gelu_large",
                (true, false) => "gemm_half_residual",
                (true, true) => "gemm_half_residual_large",
            };
            let mut times = vec![vec![]; 17];
            let mut reference: [Option<Vec<u16>>; 2] = [None, None];
            for round in 0..8 {
                for offset in 0..17 {
                    let variant = (round * 5 + offset) % 17;
                    let weight_idx = if variant == 0 {
                        0
                    } else if matches!(variant, 1 | 2 | 5 | 6 | 9 | 11 | 13 | 15) {
                        1
                    } else {
                        2
                    };
                    if residual {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                initial.contents().cast::<u16>(),
                                output.contents().cast::<u16>(),
                                m * n,
                            );
                        }
                    }
                    let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                        let c = g.q.new_command_buffer();
                        g.begin_pass(c);
                        if variant == 1 || variant == 3 {
                            w[weight_idx].quantized_epilogue(
                                &g, c, &x, &output, m, n, k, 0, 0, ep, residual,
                            );
                        } else if variant >= 5 {
                            let (packed, scales, offsets, bits) = match &w[weight_idx] {
                                MlpWeight::I8 { packed, scales } => (packed, scales, scales, 8),
                                MlpWeight::I4 {
                                    packed,
                                    scales,
                                    offsets,
                                } => (packed, scales, offsets, 4),
                                _ => unreachable!(),
                            };
                            let half = variant >= 9;
                            let pipe = match variant {
                                11 | 12 => Some("ping16"),
                                13 | 14 => Some("ping32"),
                                15 | 16 => Some("matrix"),
                                _ => None,
                            };
                            let wide = variant == 6 || variant == 8;
                            let kernel = format!(
                                "gemm_i{bits}_{}_{}",
                                if residual { "residual" } else { "gelu" },
                                if let Some(kind) = pipe {
                                    match (kind, large) {
                                        ("ping16", true) => "ping16_large",
                                        ("ping16", false) => "ping16",
                                        ("ping32", true) => "ping32_large",
                                        ("ping32", false) => "ping32",
                                        (_, true) => "matrix_large",
                                        (_, false) => "matrix",
                                    }
                                } else if half {
                                    if large {
                                        "half_large"
                                    } else {
                                        "half"
                                    }
                                } else if wide {
                                    "wide"
                                } else {
                                    "k64"
                                }
                            );
                            g.dispatch(
                                c,
                                &kernel,
                                &[&x, packed, &output, scales, offsets, ep],
                                &[&shape],
                                if half {
                                    grid
                                } else {
                                    size(
                                        n.div_ceil(if wide { 128 } else { 64 }),
                                        m.div_ceil(if wide { 64 } else { 128 }),
                                    )
                                },
                                if half { threads } else { 256 },
                                true,
                            );
                        } else {
                            let dense = if variant == 0 {
                                let MlpWeight::Dense(b) = &w[0] else {
                                    unreachable!()
                                };
                                b
                            } else {
                                w[weight_idx].unpack(&g, c, &scratch, n, k);
                                &scratch
                            };
                            g.dispatch(
                                c,
                                dense_name,
                                &[&x, dense, &output, ep],
                                &[&shape],
                                grid,
                                threads,
                                true,
                            );
                        }
                        let before = g.gpu_ms.get();
                        g.finish(c)?;
                        Ok(g.gpu_ms.get() - before)
                    })?;
                    if round > 0 {
                        times[variant].push(ms);
                    }
                    if variant > 0 && round == 0 {
                        let out = unsafe {
                            std::slice::from_raw_parts(output.contents().cast::<u16>(), m * n)
                        };
                        let idx = weight_idx - 1;
                        if let Some(ref before) = reference[idx] {
                            ensure!(
                                before.as_slice() == out,
                                "staged differs: {name} variant {variant}"
                            );
                        } else {
                            reference[idx] = Some(out.to_vec());
                        }
                    }
                }
            }
            let variants: Vec<_> = [
                "dense",
                "i8_tile",
                "i8_staged",
                "i4_tile",
                "i4_staged",
                "i8_k64",
                "i8_wide",
                "i4_k64",
                "i4_wide",
                "i8_half",
                "i4_half",
                "i8_ping16",
                "i4_ping16",
                "i8_ping32",
                "i4_ping32",
                "i8_matrix",
                "i4_matrix",
            ]
            .iter()
            .zip(times.iter_mut())
            .map(|(name, t)| {
                t.sort_by(f64::total_cmp);
                json!({"variant":name,"median_ms":t[t.len()/2],"samples_ms":t})
            })
            .collect();
            let row = json!({"projection":name,"m":m,"n":n,"k":k,"staged_exact":true,"scratch_bytes":MLP*D*2,"variants":variants});
            eprintln!("{row}");
            reports.push(row);
        }
    }
    println!("{}", json!({"device":g.d.name(),"runs":reports}));
    Ok(())
}
pub(crate) fn quant_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal quant-bench DIT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let w = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let mut rows = vec![];
    for (name, n, k) in [("mlp.layer1", MLP, D), ("mlp.layer2", D, MLP)] {
        let m = 2880usize;
        let x: Vec<u16> = noise(42, m * k)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let x = g.data(bytes(&x));
        let key = format!("blocks.2.{name}.weight");
        let d = MlpWeight::load(&g, &w, &key, n, k, 16)?;
        let q8 = MlpWeight::load(&g, &w, &key, n, k, 8)?;
        let q4 = MlpWeight::load(&g, &w, &key, n, k, 4)?;
        let y: Vec<_> = (0..5).map(|_| g.alloc(m * n * 2)).collect();
        let mut times = vec![vec![]; 5];
        for round in 0..4 {
            for offset in 0..5 {
                let i = (round + offset) % 5;
                let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let c = g.q.new_command_buffer();
                    let shape = [m as u32, n as u32, k as u32];
                    let grid = size(n.div_ceil(64), m.div_ceil(64));
                    match i {
                        0 => d.linear(&g, c, &x, &y[i], m, n, k, 0, 0, None),
                        1 => q8.linear(&g, c, &x, &y[i], m, n, k, 0, 0, None),
                        2 => q4.linear(&g, c, &x, &y[i], m, n, k, 0, 0, None),
                        3 => {
                            if let MlpWeight::I8 { packed, scales } = &q8 {
                                g.dispatch(
                                    c,
                                    "gemm_i8_wide",
                                    &[&x, packed, &y[i], scales],
                                    &[&shape],
                                    grid,
                                    128,
                                    true,
                                )
                            }
                        }
                        _ => {
                            if let MlpWeight::I4 {
                                packed,
                                scales,
                                offsets,
                            } = &q4
                            {
                                g.dispatch(
                                    c,
                                    "gemm_i4_wide",
                                    &[&x, packed, &y[i], scales, offsets],
                                    &[&shape],
                                    grid,
                                    128,
                                    true,
                                )
                            }
                        }
                    }
                    g.finish(c)
                })?;
                if round > 0 {
                    times[i].push(ms);
                }
            }
        }
        let read =
            |i: usize| unsafe { std::slice::from_raw_parts(y[i].contents().cast::<u16>(), m * n) };
        ensure!(
            read(1) == read(3) && read(2) == read(4),
            "wide packed kernel differs"
        );
        let names = ["dense", "int8", "int4", "int8_wide", "int4_wide"];
        let variants: Vec<_> = times
            .iter_mut()
            .enumerate()
            .map(|(i, t)| {
                t.sort_by(f64::total_cmp);
                json!({"kernel":names[i],"median_ms":t[1],"times_ms":t})
            })
            .collect();
        rows.push(
            json!({"projection":name,"m":m,"n":n,"k":k,"wide_exact":true,"variants":variants}),
        );
    }
    println!("{}", json!({"runs":rows}));
    Ok(())
}
pub(crate) fn pipeline_bench() -> Result<()> {
    let mut rows = Vec::new();
    for stage in ["text", "dit", "vae"] {
        let mut all = vec![];
        let mut filtered = vec![];
        let mut counts = (0, 0);
        for round in 0..4 {
            for offset in 0..2 {
                let mode = (round + offset) % 2;
                let (ms, count) = objc::rc::autoreleasepool(|| -> Result<(f64, usize)> {
                    let t = Instant::now();
                    let g = Gpu::new_for(if mode == 0 { "all" } else { stage })?;
                    Ok((t.elapsed().as_secs_f64() * 1000., g.p.len()))
                })?;
                if mode == 0 {
                    counts.0 = count;
                    if round > 0 {
                        all.push(ms);
                    }
                } else {
                    counts.1 = count;
                    if round > 0 {
                        filtered.push(ms);
                    }
                }
            }
        }
        all.sort_by(f64::total_cmp);
        filtered.sort_by(f64::total_cmp);
        rows.push(json!({"stage":stage,"all_pipelines":counts.0,"stage_pipelines":counts.1,"all_ms":all,"filtered_ms":filtered,"all_median_ms":all[1],"filtered_median_ms":filtered[1]}));
    }
    println!("{}", json!({"runs":rows}));
    Ok(())
}
pub(crate) fn combined_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal combined-bench DIT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let w = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let weight = w.get(&g, "blocks.0.mlp.layer2.weight", &[D, MLP], true)?;
    let mut result = vec![];
    let summary = |mut t: Vec<f64>| {
        t.sort_by(f64::total_cmp);
        json!({"median_ms":t[1],"times_ms":t})
    };
    for (width, height) in [(768usize, 960usize), (1024, 1280)] {
        let m = width * height / 256;
        let halfdata = |seed, count| {
            let v: Vec<u16> = noise(seed, count)
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let bfdata = |seed, count| {
            let v: Vec<u16> = noise(seed, count)
                .into_iter()
                .map(|x| bf16::from_f32(x).to_bits())
                .collect();
            v
        };
        let input = halfdata(10, m * MLP);
        let initial = bfdata(11, m * D);
        let modulation = g.data(bytes(&bfdata(12, 3 * D)));
        let dest = [g.alloc(m * D * 2), g.alloc(m * D * 2)];
        let scratch = g.alloc(m * D * 2);
        let mut times = [vec![], vec![]];
        for round in 0..4 {
            for off in 0..2 {
                let i = (round + off) % 2;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        initial.as_ptr(),
                        dest[i].contents().cast::<u16>(),
                        m * D,
                    );
                }
                let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let c = g.q.new_command_buffer();
                    if i == 0 {
                        g.linear(c, &input, &weight, &scratch, m, D, MLP, false);
                        g.dispatch(
                            c,
                            "residual",
                            &[&dest[i], &scratch, &modulation],
                            &[&[m as u32, D as u32]],
                            size(m * D, 1),
                            256,
                            false,
                        );
                    } else {
                        g.dispatch(
                            c,
                            "gemm_half_residual",
                            &[&input, &weight, &dest[i], &modulation],
                            &[&[m as u32, D as u32, MLP as u32]],
                            size(D.div_ceil(64), m.div_ceil(64)),
                            128,
                            true,
                        );
                    }
                    g.finish(c)
                })?;
                if round > 0 {
                    times[i].push(ms);
                }
            }
        }
        let read = |b: &Buffer| unsafe {
            std::slice::from_raw_parts(b.contents().cast::<u16>(), m * D).to_vec()
        };
        ensure!(read(&dest[0]) == read(&dest[1]), "residual mismatch");
        drop(input);
        drop(initial);
        let (q, k, v) = (
            halfdata(13, m * D),
            halfdata(14, m * D),
            halfdata(15, m * D),
        );
        let mut at = [vec![], vec![]];
        for round in 0..4 {
            for off in 0..2 {
                let i = (round + off) % 2;
                let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                    let c = g.q.new_command_buffer();
                    let shape = [m as u32, H as u32, m as u32];
                    g.dispatch(
                        c,
                        if i == 0 {
                            "attention_shared"
                        } else {
                            "attention_token_major"
                        },
                        &[&q, &k, &v, if i == 0 { &scratch } else { &dest[i] }],
                        &[&shape, &[m as u32]],
                        size(m.div_ceil(32), H),
                        128,
                        true,
                    );
                    if i == 0 {
                        g.dispatch(
                            c,
                            "heads_layout",
                            &[&scratch, &dest[i]],
                            &[&shape, &[1]],
                            size(m * D, 1),
                            256,
                            false,
                        );
                    }
                    g.finish(c)
                })?;
                if round > 0 {
                    at[i].push(ms);
                }
            }
        }
        ensure!(
            read(&dest[0]) == read(&dest[1]),
            "direct attention mismatch"
        );
        result.push(json!({"width":width,"height":height,"residual":{"exact":true,"separate":summary(times[0].clone()),"fused":summary(times[1].clone())},"attention_layout":{"exact":true,"separate":summary(at[0].clone()),"direct":summary(at[1].clone())}}));
    }
    println!("{}", json!({"runs":result}));
    Ok(())
}
pub(crate) fn mlp_tile_bench(args: &[String], registers: bool) -> Result<()> {
    ensure!(args.len() == 1, "usage: mlp-tile-bench DIT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let mut report = Vec::new();
    for (name, n, k, variants) in [
        (
            "mlp.layer1",
            MLP,
            D,
            if registers {
                [
                    "gemm_half_gelu",
                    "gemm_half_gelu_large",
                    "gemm_half_gelu_wide",
                    "gemm_half_gelu_reg24",
                    "gemm_half_gelu_reg42",
                    "gemm_half_gelu_reg22",
                    "gemm_half_gelu_reg24_small",
                    "gemm_half_gelu_load",
                    "gemm_half_gelu_load_large",
                ]
            } else {
                [
                    "gemm_half_gelu",
                    "gemm_half_gelu_large",
                    "gemm_half_gelu_wide",
                    "gemm_half_gelu_k16_22",
                    "gemm_half_gelu_k16_42",
                    "gemm_half_gelu_k16_24",
                    "gemm_half_gelu_k64_22",
                    "gemm_half_gelu_k64_42",
                    "gemm_half_gelu_k64_24",
                ]
            },
        ),
        (
            "mlp.layer2",
            D,
            MLP,
            if registers {
                [
                    "gemm_half_residual",
                    "gemm_half_residual_large",
                    "gemm_half_residual_wide",
                    "gemm_half_residual_reg24",
                    "gemm_half_residual_reg42",
                    "gemm_half_residual_reg22",
                    "gemm_half_residual_reg24_small",
                    "gemm_half_residual_load",
                    "gemm_half_residual_load_large",
                ]
            } else {
                [
                    "gemm_half_residual",
                    "gemm_half_residual_large",
                    "gemm_half_residual_wide",
                    "gemm_half_residual_k16_22",
                    "gemm_half_residual_k16_42",
                    "gemm_half_residual_k16_24",
                    "gemm_half_residual_k64_22",
                    "gemm_half_residual_k64_42",
                    "gemm_half_residual_k64_24",
                ]
            },
        ),
    ] {
        let m = 4096usize;
        let input: Vec<u16> = noise(42, m * k)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let x = g.data(bytes(&input));
        drop(input);
        let w = weights.get(&g, &format!("blocks.0.{name}.weight"), &[n, k], true)?;
        let y = g.alloc(m * n * 2);
        let gelu = n == MLP;
        let lut = gelu_lut();
        let base = if gelu { vec![] } else { vec![0u16; m * n] };
        let modulation = vec![0x3f80u16; 3 * D];
        let aux = if gelu {
            g.data(bytes(&lut))
        } else {
            g.data(bytes(&modulation))
        };
        let mut times = vec![vec![]; variants.len()];
        let mut reference = Vec::new();
        let mut exact = vec![true; variants.len()];
        for round in 0..4 {
            for off in 0..variants.len() {
                let i = (round + off) % variants.len();
                let (bm, bn, threads) = if registers {
                    [
                        (64usize, 64usize, 128usize),
                        (128, 64, 256),
                        (64, 128, 256),
                        (64, 64, 256),
                        (64, 64, 256),
                        (64, 64, 512),
                        (32, 64, 128),
                        (64, 64, 128),
                        (128, 64, 256),
                    ][i]
                } else {
                    let (bm, bn) = [(64usize, 64usize), (128, 64), (64, 128)][i % 3];
                    (bm, bn, bm * bn / 32)
                };
                if !gelu {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base.as_ptr(),
                            y.contents().cast::<u16>(),
                            base.len(),
                        );
                    }
                }
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    g.dispatch(
                        c,
                        variants[i],
                        &[&x, &w, &y, &aux],
                        &[&[m as u32, n as u32, k as u32]],
                        size(n.div_ceil(bn), m.div_ceil(bm)),
                        threads,
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
                let out = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * n) };
                if reference.is_empty() {
                    reference = out.to_vec();
                }
                exact[i] &= reference == out;
                if round > 0 {
                    times[i].push(g.gpu_ms.get());
                }
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        let row = json!({"projection":name,"m":m,"n":n,"k":k,"variants":(0..variants.len()).map(|i|json!({"kernel":variants[i],"median_ms":times[i][1],"samples":times[i],"exact":exact[i]})).collect::<Vec<_>>()});
        eprintln!("{row}");
        report.push(row);
    }
    println!("{}", json!({"runs":report}));
    Ok(())
}
pub(crate) fn tile_bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: anima-metal tile-bench DIT");
    let g = Gpu::new()?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let variants = [
        ("gemm_half_wide32", 64usize, 64usize),
        ("gemm_tile_32x64", 32, 64),
        ("gemm_tile_64x32", 64, 32),
        ("gemm_tile_64x128", 64, 128),
        ("gemm_tile_128x64", 128, 64),
    ];
    let mut report = Vec::new();
    for (width, height) in [(768usize, 960usize), (1024, 1280)] {
        let m = width * height / 256;
        for (name, n, k) in [
            ("self_attn.q_proj", D, D),
            ("mlp.layer1", MLP, D),
            ("mlp.layer2", D, MLP),
        ] {
            let input: Vec<u16> = noise(42, m * k)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let x = g.data(bytes(&input));
            drop(input);
            let w = weights.get(&g, &format!("blocks.0.{name}.weight"), &[n, k], true)?;
            let y = g.alloc(m * n * 2);
            let mut reference = Vec::new();
            let mut gpu = vec![Vec::new(); variants.len()];
            let mut wall = vec![Vec::new(); variants.len()];
            let mut exact = vec![true; variants.len()];
            for round in 0..4 {
                for off in 0..variants.len() {
                    let i = (round + off) % variants.len();
                    let (kernel, bm, bn) = variants[i];
                    g.reset_metrics();
                    let ms = objc::rc::autoreleasepool(|| -> Result<f64> {
                        let c = g.q.new_command_buffer();
                        g.dispatch(
                            c,
                            kernel,
                            &[&x, &w, &y],
                            &[&[m as u32, n as u32, k as u32]],
                            size(n.div_ceil(bn), m.div_ceil(bm)),
                            bm / 32 * bn / 32 * 32,
                            true,
                        );
                        g.finish(c)
                    })?;
                    let output =
                        unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * n) };
                    if reference.is_empty() {
                        reference = output.to_vec();
                    }
                    exact[i] &= reference == output;
                    if round > 0 {
                        wall[i].push(ms);
                        gpu[i].push(g.gpu_ms.get());
                    }
                }
            }
            let rows:Vec<_>=variants.iter().enumerate().map(|(i,(name,bm,bn))|{
                gpu[i].sort_by(f64::total_cmp);wall[i].sort_by(f64::total_cmp);
                json!({"kernel":name,"tile":[bm,bn],"exact":exact[i],"median_gpu_ms":gpu[i][1],"median_wait_ms":wall[i][1],"gpu_ms":gpu[i],"wait_ms":wall[i]})
            }).collect();
            let row = json!({"width":width,"height":height,"projection":name,"m":m,"n":n,"k":k,"variants":rows});
            eprintln!("{row}");
            report.push(row);
        }
    }
    let mut attention = Vec::new();
    for (width, height) in [(768usize, 960usize), (1024, 1280)] {
        let m = width * height / 256;
        let make = |seed| {
            let v: Vec<u16> = noise(seed, m * D)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let (q, k, v) = (make(13), make(14), make(15));
        let y = g.alloc(m * D * 2);
        let names = [
            ("attention_token_major", 4usize),
            ("attention_group2", 2),
            ("attention_group8", 8),
        ];
        let mut times = vec![vec![]; 3];
        let mut exact = vec![true; 3];
        let mut reference = Vec::new();
        for round in 0..4 {
            for off in 0..3 {
                let i = (round + off) % 3;
                let (name, groups) = names[i];
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    let shape = [m as u32, H as u32, m as u32];
                    g.dispatch(
                        c,
                        name,
                        &[&q, &k, &v, &y],
                        &[&shape, &[m as u32]],
                        size(m.div_ceil(groups * 8), H),
                        groups * 32,
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
                let out = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * D) };
                if reference.is_empty() {
                    reference = out.to_vec();
                }
                exact[i] &= reference == out;
                if round > 0 {
                    times[i].push(g.gpu_ms.get());
                }
            }
        }
        let variants:Vec<_>=names.iter().enumerate().map(|(i,(name,groups))|{times[i].sort_by(f64::total_cmp);json!({"kernel":name,"simdgroups":groups,"exact":exact[i],"median_gpu_ms":times[i][1],"gpu_ms":times[i]})}).collect();
        let row = json!({"width":width,"height":height,"variants":variants});
        eprintln!("{row}");
        attention.push(row);
    }
    println!(
        "{}",
        json!({"gpu":g.d.name(),"runs":report,"attention":attention})
    );
    Ok(())
}
pub(crate) fn sparse_exec_kernel(mode: usize) -> (&'static str, usize) {
    [
        ("attention_sparse_spatial", 8),
        ("attention_sparse_g4", 4),
        ("attention_sparse_skip", 8),
        ("attention_sparse_g4_skip", 4),
        ("attention_sparse_direct", 4),
        ("attention_sparse_transpose", 8),
        ("attention_sparse_pair", 8),
        ("attention_sparse_pair_skip", 8),
        ("attention_sparse_matrix", 8),
        ("attention_sparse_vector", 8),
    ][mode]
}
pub(crate) fn sparse_exec_kernel_names() -> [&'static str; 10] {
    std::array::from_fn(|i| sparse_exec_kernel(i).0)
}
pub(crate) fn sparse_exec_bench() -> Result<()> {
    let g = Gpu::new_for("sparse-bench")?;
    let m = 16384usize;
    let heads = 4usize;
    let make = |seed| {
        let v: Vec<u16> = noise(seed, m * heads * 128)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        g.data(bytes(&v))
    };
    let (q, k, v) = (make(13), make(14), make(15));
    let y = g.alloc(m * heads * 256);
    let (_, order) = spatial_order(128, 128);
    let order = g.data(bytes(&order));
    let nk = m / 32;
    let nq = m / 64;
    let mut masks = vec![255u8; heads * nq * nk];
    let mut rng = 42u64;
    for h in 0..heads {
        for x in 0..nq {
            for k in 0..nk {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Correlated pruning: ~25% whole tiles, then ~30% of remaining bits.
                let b = if k.abs_diff(x * 2) < 4 {
                    255
                } else if rng >> 60 < 4 {
                    0
                } else {
                    (rng >> 32) as u8 | (rng >> 40) as u8
                };
                masks[(h * nq + x) * nk + k] = b;
            }
        }
    }
    let mask = g.data(&masks);
    let mut times = vec![vec![]; 10];
    let mut exact = [true; 10];
    let mut reference = vec![];
    for round in 0..4 {
        for off in 0..10 {
            let i = (round + off) % 10;
            let (name, groups) = sparse_exec_kernel(i);
            g.reset_metrics();
            objc::rc::autoreleasepool(|| -> Result<()> {
                let c = g.q.new_command_buffer();
                g.dispatch(
                    c,
                    name,
                    &[&q, &k, &v, &y, &mask, &order],
                    &[&[m as u32, heads as u32, m as u32], &[m as u32]],
                    size(m / (groups * 8), heads),
                    groups * 32,
                    true,
                );
                g.finish(c)?;
                Ok(())
            })?;
            let out =
                unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * heads * 128) };
            if reference.is_empty() {
                reference = out.to_vec();
            } else {
                exact[i] &= reference == out;
            }
            if round > 0 {
                times[i].push(g.gpu_ms.get());
            }
        }
    }
    let rows:Vec<_>=times.iter_mut().enumerate().map(|(i,t)|{t.sort_by(f64::total_cmp);json!({"mode":i,"kernel":sparse_exec_kernel(i).0,"gpu_ms":t,"median_ms":t[1],"exact":exact[i]})}).collect();
    println!(
        "{}",
        json!({"tokens":m,"heads":heads,"masked_fraction":1.-masks.iter().map(|b|b.count_ones() as f64).sum::<f64>()/(masks.len()*8) as f64,"runs":rows})
    );
    Ok(())
}
pub(crate) fn attention_scale_bench(
    mixed: bool,
    direct: bool,
    extra: bool,
    transpose: bool,
) -> Result<()> {
    let g = Gpu::new()?;
    let exact_variants = [
        ("attention_group8", 8usize),
        ("attention_group8_wide", 8),
        ("attention_group16", 16),
        ("attention_group16_wide", 16),
    ];
    let mixed_variants = [
        ("attention_group8_wide", 8usize),
        ("attention_group8_wide_half", 8),
    ];
    let direct_variants = [
        ("attention_group8_wide", 8usize),
        ("attention_direct_load", 8),
    ];
    let extra_variants = [
        ("attention_group8_wide", 8usize),
        ("attention_skip_scale", 8),
        ("attention_float_v", 8),
    ];
    let transpose_variants = [
        ("attention_group8_wide", 8usize),
        ("attention_transpose_k", 8),
        ("attention_swizzle32", 8),
        ("attention_swizzle64", 8),
    ];
    let variants = if transpose {
        &transpose_variants[..]
    } else if extra {
        &extra_variants[..]
    } else if direct {
        &direct_variants[..]
    } else if mixed {
        &mixed_variants[..]
    } else {
        &exact_variants[..]
    };
    let mut report = Vec::new();
    for (width, height) in [(1024usize, 1280usize), (1536, 1920), (2048, 2048)] {
        let m = width * height / 256;
        let make = |seed| {
            let v: Vec<u16> = noise(seed, m * D)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let (q, k, v) = (make(13), make(14), make(15));
        let y = g.alloc(m * D * 2);
        let mut reference = Vec::new();
        let mut times = vec![vec![]; variants.len()];
        let mut errors = vec![Value::Null; variants.len()];
        for round in 0..4 {
            for off in 0..variants.len() {
                let i = (round + off) % variants.len();
                let (name, groups) = variants[i];
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    let shape = [m as u32, H as u32, m as u32];
                    g.dispatch(
                        c,
                        name,
                        &[&q, &k, &v, &y],
                        &[&shape, &[m as u32]],
                        size(m.div_ceil(groups * 8), H),
                        groups * 32,
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
                let out = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * D) };
                if reference.is_empty() {
                    reference = out.to_vec();
                }
                if !mixed {
                    ensure!(reference == out, "attention layout mismatch {name}");
                } else {
                    let (mut sq, mut ref_sq, mut max, mut different) = (0f64, 0f64, 0f64, 0usize);
                    for (&a, &b) in reference.iter().zip(out) {
                        let x = f16::from_bits(a).to_f32() as f64;
                        let y = f16::from_bits(b).to_f32() as f64;
                        ensure!(x.is_finite() && y.is_finite(), "nonfinite attention");
                        let d = (x - y).abs();
                        sq += d * d;
                        ref_sq += x * x;
                        max = max.max(d);
                        different += usize::from(a != b);
                    }
                    errors[i] = json!({"exact":different==0,"different":different,"relative_rmse":(sq/ref_sq.max(1e-30)).sqrt(),"max_abs":max});
                }
                if round > 0 {
                    times[i].push(g.gpu_ms.get());
                }
            }
        }
        let rows:Vec<_>=variants.iter().enumerate().map(|(i,(name,groups))|{times[i].sort_by(f64::total_cmp);json!({"kernel":name,"queries":groups*8,"exact":if mixed{errors[i]["exact"].as_bool().unwrap_or(false)}else{true},"error":errors[i],"median_gpu_ms":times[i][1],"gpu_ms":times[i]})}).collect();
        let row = json!({"width":width,"height":height,"variants":rows});
        eprintln!("{row}");
        report.push(row);
    }
    println!("{}", json!({"gpu":g.d.name(),"runs":report}));
    Ok(())
}
pub(crate) fn pool_bench() -> Result<()> {
    let g = Gpu::new()?;
    let mut report = Vec::new();
    for (width, height) in [(1024usize, 1280usize), (1536, 1920), (2048, 2048)] {
        let m = width * height / 256;
        let make = |seed| {
            let v: Vec<u16> = noise(seed, m * D)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let (q, k, v) = (make(13), make(14), make(15));
        let (pk, pv) = (g.alloc(m * D / 2), g.alloc(m * D / 2));
        let y = g.alloc(m * D * 2);
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let mut outputs = [Vec::new(), Vec::new(), Vec::new()];
        for round in 0..4 {
            for off in 0..3 {
                let i = (round + off) % 3;
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    g.begin_pass(c);
                    if i != 0 {
                        g.dispatch(
                            c,
                            "pool_kv_2x2",
                            &[&k, &v, &pk, &pv],
                            &[&[(width / 16) as u32, (height / 16) as u32]],
                            size(m * D / 4, 1),
                            256,
                            false,
                        );
                    }
                    let stored = if i != 0 { m / 4 } else { m };
                    if i == 2 {
                        g.dispatch(
                            c,
                            "attention_hybrid",
                            &[&q, &pk, &pv, &y, &k, &v],
                            &[
                                &[m as u32, H as u32, stored as u32],
                                &[stored as u32],
                                &[(width / 16) as u32, 4],
                            ],
                            size(m.div_ceil(64), H),
                            256,
                            true,
                        );
                    } else {
                        g.dispatch(
                            c,
                            "attention_group8_wide",
                            &[
                                &q,
                                if i != 0 { &pk } else { &k },
                                if i != 0 { &pv } else { &v },
                                &y,
                            ],
                            &[&[m as u32, H as u32, stored as u32], &[stored as u32]],
                            size(m.div_ceil(64), H),
                            256,
                            true,
                        );
                    }
                    g.finish(c)?;
                    Ok(())
                })?;
                if round > 0 {
                    times[i].push(g.gpu_ms.get());
                }
                if round == 0 {
                    outputs[i] =
                        unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * D) }
                            .to_vec();
                }
            }
        }
        let error = |i: usize| -> Result<f64> {
            let (mut sq, mut norm) = (0f64, 0f64);
            for (&a, &b) in outputs[0].iter().zip(&outputs[i]) {
                let a = f16::from_bits(a).to_f32() as f64;
                let b = f16::from_bits(b).to_f32() as f64;
                ensure!(a.is_finite() && b.is_finite(), "nonfinite pooled attention");
                sq += (a - b) * (a - b);
                norm += a * a;
            }
            Ok((sq / norm.max(1e-30)).sqrt())
        };
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        let row = json!({"width":width,"height":height,"full_keys":m,"pooled_keys":m/4,"extra_workspace_bytes":m*D,"full_ms":times[0],"pool_plus_attention_ms":times[1],"full_median_ms":times[0][1],"pool_median_ms":times[1][1],"synthetic_relative_rmse":error(1)?,"hybrid_relative_rmse":error(2)?,"hybrid_ms":times[2],"hybrid_median_ms":times[2][1],"hybrid_local_rows":4});
        eprintln!("{row}");
        report.push(row);
    }
    println!("{}", json!({"gpu":g.d.name(),"runs":report}));
    Ok(())
}
pub(crate) fn vae_attention_bench() -> Result<()> {
    let g = Gpu::new()?;
    let variants = [
        ("vae_attention", 2usize),
        ("vae_attention_wide", 2),
        ("vae_attention_group4", 4),
        ("vae_attention_group8", 8),
    ];
    let mut rows = Vec::new();
    for (width, height) in [(1024usize, 1280usize), (2048, 2048)] {
        let m = width * height / 64;
        let make = |seed| {
            let v: Vec<u16> = noise(seed, m * 384)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            g.data(bytes(&v))
        };
        let (q, k, v) = (make(21), make(22), make(23));
        let y = g.alloc(m * 384 * 2);
        let mut reference = Vec::new();
        let mut times = vec![vec![]; 4];
        // Three rotated samples at 1024x1280; one sample per variant at 2K.
        for round in 0..if width == 2048 { 1 } else { 3 } {
            for off in 0..4 {
                let i = (round + off) % 4;
                let (name, groups) = variants[i];
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    g.dispatch(
                        c,
                        name,
                        &[&q, &k, &v, &y],
                        &[&[m as u32, 1, m as u32]],
                        size(m.div_ceil(groups * 8), 1),
                        groups * 32,
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
                let out =
                    unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * 384) };
                if reference.is_empty() {
                    reference = out.to_vec();
                }
                ensure!(reference == out, "VAE attention differs {name}");
                times[i].push(g.gpu_ms.get());
                eprintln!("{width}x{height} {name}: {:.3}ms exact", g.gpu_ms.get());
            }
        }
        let values:Vec<_>=variants.iter().enumerate().map(|(i,(name,groups))|{times[i].sort_by(f64::total_cmp);json!({"kernel":name,"queries":groups*8,"exact":true,"median_gpu_ms":times[i][times[i].len()/2],"gpu_ms":times[i]})}).collect();
        rows.push(json!({"width":width,"height":height,"variants":values}));
    }
    println!("{}", json!({"gpu":g.d.name(),"runs":rows}));
    Ok(())
}

pub(crate) fn reference_block_bench(args: &[String]) -> Result<()> {
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let weights = Weights {
        st: SafeTensors::deserialize(&map)?,
    };
    let g = Gpu::new()?;
    let t = Instant::now();
    let block = Block::load(&g, &weights, 0, 16)?;
    let mut rows = Vec::new();
    let root = Path::new(&args[1]);
    for dir in ["512x640", "768x960", "1024x1280"] {
        let p = root.join(dir);
        let meta: Value = serde_json::from_slice(&fs::read(p.join("meta.json"))?)?;
        let m = meta["tokens"].as_u64().context("tokens")? as usize;
        let s = meta["context_tokens"].as_u64().context("context")? as usize;
        ensure!(m > 0 && m <= 16384 && s > 0 && s <= 4096, "invalid fixture");
        let w = Work::new(&g, &p, &root.join("context.bin"), m, s)?;
        let input = fs::read(p.join("x.bin"))?;
        let reference = words(&fs::read(p.join("reference.bin"))?);
        // SiLU is calculated once per time embedding, rather than once per layer.
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "silu_bf",
            &[&w.emb],
            &[&[D as u32]],
            size(D, 1),
            256,
            false,
        );
        g.finish(c)?;
        let mut ms = Vec::new();
        let mut alloc = 0;
        let mut parity = json!(null);
        for i in 0..4 {
            unsafe {
                std::ptr::copy_nonoverlapping(input.as_ptr(), w.x.contents().cast(), input.len());
            }
            let mut c = g.q.new_command_buffer();
            let start = Instant::now();
            w.block(&g, &mut c, &block)?;
            g.finish(c)?;
            if i > 0 {
                ms.push(start.elapsed().as_secs_f64() * 1000.);
            }
            alloc = g.d.current_allocated_size();
            let output = unsafe { std::slice::from_raw_parts(w.x.contents().cast::<u16>(), m * D) };
            parity = compare(output, &reference)?;
        }
        let row = json!({"size":dir,"tokens":m,"context_tokens":s,"mlx_ms":meta["mlx_ms"],"rust_wall_ms":ms,"metal_allocated_bytes":alloc,"parity":parity});
        println!("{}", row);
        rows.push(row);
    }
    println!(
        "{}",
        json!({"gpu":g.d.name(),"setup_and_runs_seconds":t.elapsed().as_secs_f64(),"runs":rows})
    );
    Ok(())
}
