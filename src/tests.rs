#[test]
fn large_sparse_screen_preserves_local_and_last_uncertain_key() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    for (nk, kernel) in [
        (1152usize, "sparse_screen_3k"),
        (1152, "sparse_screen_4k"),
        (2048, "sparse_screen_4k"),
    ] {
        let nq = 8usize;
        let q = g.data(bytes(&vec![f16::from_f32(1.).to_bits(); nq * 128]));
        let k: Vec<u16> = (0..nk * 128)
            .map(|i| f16::from_f32(if i / 128 < 2 { 1. } else { -1. }).to_bits())
            .collect();
        let k = g.data(bytes(&k));
        let qc = g.data(bytes(&[1f32; 8]));
        let mut cohesion = vec![1f32; nk];
        cohesion[nk - 1] = 0.;
        let kc = g.data(bytes(&cohesion));
        let mask = g.alloc(nk);
        let stats = g.data(bytes(&[0u32; 32]));
        let c = g.q.new_command_buffer();
        let shape = [nq as u32, nk as u32];
        let settings = [0.08f32.to_bits(), 0.35f32.to_bits()];
        let tw = [24u32];
        let zero = [0u32];
        let mut params: Vec<&[u32]> = vec![&shape, &settings, &tw];
        if kernel == "sparse_screen_4k" {
            params.push(&zero);
        }
        g.dispatch(
            c,
            kernel,
            &[&q, &k, &qc, &kc, &mask, &stats],
            &params,
            size(1, 1),
            256,
            true,
        );
        g.finish(c)?;
        let bits = unsafe { std::slice::from_raw_parts(mask.contents().cast::<u8>(), nk) };
        assert!(bits.iter().any(|&v| v == 0));
        assert_eq!(bits[0], 255);
        assert_eq!(bits[1], 255);
        assert_eq!(bits[nk - 1], 255);
        for row in 0..8 {
            for j in 0..nk {
                let q = row / 4;
                let dx = ((q / 2) % 24) as i32 - ((j / 2) % 24) as i32;
                let dy = ((q / 2) / 24 * 2 + q % 2) as i32 - ((j / 2) / 24 * 2 + j % 2) as i32;
                if dx.abs() <= 1 && dy.abs() <= 1 {
                    assert_ne!(bits[j] & (1 << row), 0);
                }
            }
        }
    }
    Ok(())
}
#[test]
fn spectral_rope_restores_local_not_global_frequencies() {
    let (co, si) = rope_at_sigma(64, 64, 512, 0.);
    let (full_c, full_s) = rope(64, 64);
    let (scaled_c, scaled_s) = rope_at_reference(64, 64, 512);
    let k = (9 * 64 + 9) * 64;
    // Reference 512 means 32 tokens: the fastest band makes ~5 turns,
    // so it is partially restored; slowest band remains compressed.
    assert_ne!(si[k + 22], scaled_s[k + 22]);
    assert_ne!(si[k + 22], full_s[k + 22]);
    assert_eq!(co[k + 42], scaled_c[k + 42]);
    assert_eq!(si[k + 42], scaled_s[k + 42]);
    assert_eq!(rope_at_sigma(64, 64, 512, 1.), (scaled_c, scaled_s));
    assert_eq!(rope_at_sigma(32, 32, 512, 0.), rope(32, 32));
    assert_eq!(co[k], full_c[k]);
    assert!(valid_image_extent(2304, 4096));
    assert!(valid_image_extent(4096, 4096));
    assert!(!valid_image_extent(4112, 4096));
}
#[test]
fn rope_reference_preserves_native_grid_and_compresses_large_positions() {
    assert_eq!(rope(32, 32), rope_at_reference(32, 32, 512));
    let (base_c, base_s) = rope(32, 32);
    let (large_c, large_s) = rope_at_reference(64, 64, 512);
    for (y, x) in [(0, 0), (1, 3), (31, 31)] {
        let b = (y * 32 + x) * 64;
        let a = (2 * y * 64 + 2 * x) * 64;
        assert_eq!(&base_c[b..b + 64], &large_c[a..a + 64]);
        assert_eq!(&base_s[b..b + 64], &large_s[a..a + 64]);
    }
    assert_eq!(rope(4, 8), rope_at_reference(4, 8, 0));
}
#[test]
fn refine_latent_interpolates_channel_major_and_mixes_noise() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let source: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let src = g.data(bytes(&source));
    let z = g.data(bytes(&vec![1f32; 256]));
    let out = g.alloc(256 * 4);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "refine_latent",
        &[&src, &z, &out],
        &[&[2, 2, 4, 4], &[0.25f32.to_bits()]],
        size(256, 1),
        256,
        false,
    );
    g.finish(c)?;
    let got = unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), 256) };
    for channel in 0..16 {
        for y in 0..4 {
            for x in 0..4 {
                let fx = ((x as f32 + 0.5) / 2. - 0.5).clamp(0., 1.);
                let fy = ((y as f32 + 0.5) / 2. - 0.5).clamp(0., 1.);
                let expected = (channel as f32 * 4. + fx + 2. * fy) * 0.75 + 0.25;
                assert_eq!(got[channel * 16 + y * 4 + x], expected);
            }
        }
    }
    Ok(())
}
#[test]
fn mlp_energy_mask_and_sparse_gemm_respect_budget() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let m = 128usize;
    let k = MLP;
    let n = 64usize;
    let data: Vec<u16> = (0..m * k)
        .map(|i| {
            let group = (i % k) / 32;
            f16::from_f32(if group < 64 {
                0.01
            } else if group < 128 {
                0.1
            } else {
                0.5
            })
            .to_bits()
        })
        .collect();
    let a = g.data(bytes(&data));
    let energy = g.alloc(256 * 4);
    let mask = g.alloc(256);
    let stats = g.data(bytes(&[0u32; 84]));
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "mlp_tile_energy",
        &[&a, &energy],
        &[&[m as u32, 128]],
        size(256, 1),
        128,
        true,
    );
    g.dispatch(
        c,
        "mlp_tile_select",
        &[&energy, &mask, &stats],
        &[&[0.005f32.to_bits()], &[0]],
        size(1, 1),
        256,
        true,
    );
    g.finish(c)?;
    let bits = unsafe { std::slice::from_raw_parts(mask.contents().cast::<u8>(), 256) };
    assert!(bits[..64].iter().all(|&v| v == 0));
    assert!(bits[128..].iter().all(|&v| v == 1));
    let stats = unsafe { std::slice::from_raw_parts(stats.contents().cast::<u32>(), 84) };
    assert!(stats[0] > 0 && stats[1] == 256 && f32::from_bits(stats[2]) <= 0.005001);
    // Compare the sparse kernel against a dense matrix multiply with
    // exactly the same masked input and residual.
    let mut masked = data.clone();
    for (i, v) in masked.iter_mut().enumerate() {
        if bits[(i % k) / 32] == 0 {
            *v = 0;
        }
    }
    let a0 = g.data(bytes(&masked));
    let weight: Vec<u16> = (0..n * k)
        .map(|i| f16::from_f32((i % 23) as f32 / 64. - 0.15).to_bits())
        .collect();
    let w = g.data(bytes(&weight));
    let x = vec![bf16::from_f32(0.25).to_bits(); m * n];
    let o0 = g.data(bytes(&x));
    let o1 = g.data(bytes(&x));
    let mut mods = vec![0u16; 3 * n];
    mods[2 * n..].fill(bf16::from_f32(1.).to_bits());
    let mods = g.data(bytes(&mods));
    let shape = [m as u32, n as u32, k as u32];
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "gemm_half_residual_large",
        &[&a0, &w, &o0, &mods],
        &[&shape],
        size(1, 1),
        256,
        true,
    );
    g.dispatch(
        c,
        "gemm_half_residual_sparse128",
        &[&a, &w, &o1, &mods, &mask],
        &[&shape],
        size(1, 1),
        256,
        true,
    );
    g.finish(c)?;
    assert_eq!(
        unsafe { std::slice::from_raw_parts(o0.contents().cast::<u16>(), m * n) },
        unsafe { std::slice::from_raw_parts(o1.contents().cast::<u16>(), m * n) }
    );
    Ok(())
}

#[test]
fn compact_mlp_axes_follow_same_channel_order() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let channels = 64usize;
    let order: Vec<u32> = (0..channels).map(|i| (MLP - 1 - i * 7) as u32).collect();
    let map = g.data(bytes(&order));
    let src: Vec<u16> = (0..D * MLP)
        .map(|i| ((i ^ (i >> 8)) & 65535) as u16)
        .collect();
    let srcbuf = g.data(bytes(&src));
    let up = g.alloc(channels * D * 2);
    let down = g.alloc(channels * D * 2);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "mlp_compact_up",
        &[&srcbuf, &up, &map],
        &[&[channels as u32]],
        size(channels * D / 8, 1),
        256,
        false,
    );
    g.dispatch(
        c,
        "mlp_compact_down",
        &[&srcbuf, &down, &map],
        &[&[channels as u32]],
        size(channels * D, 1),
        256,
        false,
    );
    g.finish(c)?;
    let a = unsafe { std::slice::from_raw_parts(up.contents().cast::<u16>(), channels * D) };
    let b = unsafe { std::slice::from_raw_parts(down.contents().cast::<u16>(), channels * D) };
    for r in 0..channels {
        assert_eq!(
            &a[r * D..(r + 1) * D],
            &src[order[r] as usize * D..(order[r] as usize + 1) * D]
        );
    }
    for r in 0..D {
        for c in 0..channels {
            assert_eq!(b[r * channels + c], src[r * MLP + order[c] as usize]);
        }
    }
    Ok(())
}
#[test]
fn spatial_order_and_fused_qkv_layout_are_correct() -> Result<()> {
    let (h, w) = (16usize, 24usize);
    let (map, order) = spatial_order(h, w);
    for t in 0..h * w {
        assert_eq!(order[map[t] as usize], t as u32);
    }
    for tile in order.chunks_exact(64) {
        let x = tile[0] as usize % w;
        let y = tile[0] as usize / w;
        for &t in tile {
            assert!((x..x + 8).contains(&(t as usize % w)));
            assert!((y..y + 8).contains(&(t as usize / w)));
        }
        for cell in tile.chunks_exact(8) {
            let x = cell[0] as usize % w;
            let y = cell[0] as usize / w;
            for &t in cell {
                assert!((x..x + 4).contains(&(t as usize % w)));
                assert!((y..y + 2).contains(&(t as usize / w)));
            }
        }
    }
    let g = Gpu::new_for("dit")?;
    let m = h * w;
    let mp = g.data(bytes(&map));
    let inverse = g.data(bytes(&order));
    let x: Vec<u16> = (0..m * 128)
        .map(|i| f16::from_f32((i % 47) as f32 / 32. - 0.7).to_bits())
        .collect();
    let a = g.data(bytes(&x));
    let norm = g.data(bytes(&vec![f16::from_f32(1.).to_bits(); 128]));
    let (co, si) = rope(h, w);
    let co = g.data(bytes(&co));
    let si = g.data(bytes(&si));
    let q0 = g.alloc(m * 256);
    let q1 = g.alloc(m * 256);
    let v0 = g.alloc(m * 256);
    let v1 = g.alloc(m * 256);
    let weights: Vec<u16> = (0..128 * 128)
        .map(|i| f16::from_f32((i % 19) as f32 / 32. - 0.25).to_bits())
        .collect();
    let weights = g.data(bytes(&weights));
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "norm_heads",
        &[&a, &norm, &co, &si, &q0],
        &[&[m as u32, 1, m as u32], &[1]],
        size(m, 1),
        32,
        true,
    );
    g.dispatch(
        c,
        "norm_heads_spatial",
        &[&a, &norm, &co, &si, &q1, &mp],
        &[&[m as u32, 1, m as u32], &[1]],
        size(m, 1),
        32,
        true,
    );
    g.dispatch(
        c,
        "gemm_half_head_major",
        &[&a, &weights, &v0],
        &[&[m as u32, 128, 128]],
        size(2, m / 64),
        128,
        true,
    );
    g.dispatch(
        c,
        "gemm_half_head_spatial",
        &[&a, &weights, &v1, &mp],
        &[&[m as u32, 128, 128]],
        size(2, m / 64),
        128,
        true,
    );
    g.finish(c)?;
    for (a, b) in [(&q0, &q1), (&v0, &v1)] {
        let a = unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * 128) };
        let b = unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * 128) };
        for t in 0..m {
            let u = map[t] as usize;
            assert_eq!(&a[t * 128..(t + 1) * 128], &b[u * 128..(u + 1) * 128]);
        }
    }
    // A zero key and one distinct value tile per group make the output
    // exactly known, including the original raster position after scatter.
    let key = g.data(bytes(&vec![0u16; m * 128]));
    let vv: Vec<u16> = (0..m * 128)
        .map(|i| f16::from_f32((i / (64 * 128)) as f32 / 8.).to_bits())
        .collect();
    let value = g.data(bytes(&vv));
    let nk = m / 32;
    let mut bits = vec![0u8; m / 64 * nk];
    for g in 0..m / 64 {
        bits[g * nk + 2 * g] = 255;
    }
    let mask = g.data(&bits);
    let out = g.alloc(m * 256);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "attention_sparse_spatial",
        &[&q1, &key, &value, &out, &mask, &inverse],
        &[&[m as u32, 1, m as u32], &[m as u32]],
        size(m / 64, 1),
        256,
        true,
    );
    g.finish(c)?;
    let got = unsafe { std::slice::from_raw_parts(out.contents().cast::<u16>(), m * 128) };
    for t in 0..m {
        assert!(got[t * 128..(t + 1) * 128]
            .iter()
            .all(|&v| v == f16::from_f32((map[t] as usize / 64) as f32 / 8.).to_bits()));
    }
    Ok(())
}
#[test]
fn pv_mass_budget_bounds_omitted_value_contribution() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (qrows, krows) = (64usize, 256usize);
    let q = g.data(bytes(&vec![0u16; qrows * 128]));
    let k = g.data(bytes(&vec![0u16; krows * 128]));
    let vals: Vec<u16> = (0..krows * 128)
        .map(|i| f16::from_f32((i / 128 % 7) as f32 / 6.).to_bits())
        .collect();
    let v = g.data(bytes(&vals));
    let refout = g.alloc(qrows * 128 * 2);
    let out = g.alloc(qrows * 128 * 2);
    let stats = g.data(bytes(&[0u32; 32]));
    let shape = [qrows as u32, 1, krows as u32];
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "attention_group8_wide",
        &[&q, &k, &v, &refout],
        &[&shape, &[krows as u32]],
        size(1, 1),
        256,
        true,
    );
    g.dispatch(
        c,
        "attention_budget_pv",
        &[&q, &k, &v, &out, &stats],
        &[&shape, &[krows as u32], &[0.1f32.to_bits()]],
        size(1, 1),
        256,
        true,
    );
    g.finish(c)?;
    let counts = unsafe { std::slice::from_raw_parts(stats.contents().cast::<u32>(), 32) };
    assert!(counts[0] > 0 && f32::from_bits(counts[1]) <= 0.100001);
    let a = unsafe { std::slice::from_raw_parts(refout.contents().cast::<u16>(), qrows * 128) };
    let b = unsafe { std::slice::from_raw_parts(out.contents().cast::<u16>(), qrows * 128) };
    assert!(a
        .iter()
        .zip(b)
        .all(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs() <= 0.101));
    Ok(())
}
#[test]
fn sparse_screen_packed_mask_keeps_local_and_uncertain_blocks() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let m = 256usize;
    let nq = m / 8;
    let nk = m / 32;
    let q = g.data(bytes(&vec![f16::from_f32(1.).to_bits(); m * 128]));
    let keys: Vec<u16> = (0..m * 128)
        .map(|i| {
            let r = i / 128;
            f16::from_f32(if r < 32 {
                1.
            } else if r >= 224 {
                if r % 2 == 0 {
                    1.
                } else {
                    -1.
                }
            } else {
                -1.
            })
            .to_bits()
        })
        .collect();
    let k = g.data(bytes(&keys));
    let v = g.data(bytes(&keys));
    let qm = g.alloc(nq * 256);
    let km = g.alloc(nk * 256);
    let qc = g.alloc(nq * 4);
    let kc = g.alloc(nk * 4);
    let mask = g.alloc(nq / 8 * nk);
    let stats = g.data(bytes(&[0u32; 32]));
    let a = g.alloc(m * 256);
    let b = g.alloc(m * 256);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "sparse_summary",
        &[&q, &qm, &qc],
        &[&[m as u32, 8]],
        size(nq, 1),
        128,
        true,
    );
    g.dispatch(
        c,
        "sparse_summary",
        &[&k, &km, &kc],
        &[&[m as u32, 32]],
        size(nk, 1),
        128,
        true,
    );
    g.dispatch(
        c,
        "sparse_screen",
        &[&qm, &km, &qc, &kc, &mask, &stats],
        &[
            &[nq as u32, nk as u32],
            &[0.02f32.to_bits(), 0.35f32.to_bits()],
            &[0],
        ],
        size(nq / 8, 1),
        256,
        true,
    );
    g.finish(c)?;
    let bits = unsafe { std::slice::from_raw_parts(mask.contents().cast::<u8>(), nq / 8 * nk) };
    assert!(bits.iter().any(|&v| v == 0));
    for row in 0..nq {
        let group = row / 8;
        let bit = 1 << (row % 8);
        assert_ne!(bits[group * nk + 7] & bit, 0); // incohesive key block
        for j in 0..nk {
            if j.abs_diff(row / 4) <= 1 {
                assert_ne!(bits[group * nk + j] & bit, 0);
            }
        }
    }
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "sparse_screen",
        &[&qm, &km, &qc, &kc, &mask, &stats],
        &[
            &[nq as u32, nk as u32],
            &[0f32.to_bits(), 0.35f32.to_bits()],
            &[0],
        ],
        size(nq / 8, 1),
        256,
        true,
    );
    g.dispatch(
        c,
        "attention_group8_wide",
        &[&q, &k, &v, &a],
        &[&[m as u32, 1, m as u32], &[m as u32]],
        size(m / 64, 1),
        256,
        true,
    );
    g.dispatch(
        c,
        "attention_sparse_screened",
        &[&q, &k, &v, &b, &mask],
        &[&[m as u32, 1, m as u32], &[m as u32]],
        size(m / 64, 1),
        256,
        true,
    );
    g.finish(c)?;
    assert!(
        unsafe { std::slice::from_raw_parts(mask.contents().cast::<u8>(), nq / 8 * nk) }
            .iter()
            .all(|&v| v == 255)
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * 128) },
        unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * 128) }
    );
    Ok(())
}
#[test]
fn dense_head_slices_match_unsliced_output() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (m, heads) = (256usize, 4usize);
    let make = |seed| {
        g.data(bytes(
            &noise(seed, m * heads * 128)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect::<Vec<_>>(),
        ))
    };
    let (q, k, v) = (make(123), make(456), make(789));
    let (a, b) = (g.alloc(m * heads * 256), g.alloc(m * heads * 256));
    let shape = [m as u32, heads as u32, m as u32];
    let stored = [m as u32];
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "attention_group8_wide",
        &[&q, &k, &v, &a],
        &[&shape, &stored],
        size(m / 64, heads),
        256,
        true,
    );
    g.finish(c)?;
    for start in (0..heads).step_by(2) {
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "attention_group8_head_slice",
            &[&q, &k, &v, &b],
            &[&shape, &stored, &[start as u32]],
            size(m / 64, 2),
            256,
            true,
        );
        g.finish(c)?;
    }
    assert_eq!(
        unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * heads * 128) },
        unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * heads * 128) }
    );
    Ok(())
}
// Query only the first 64 tokens per head, but retain the entire 4K K/V
// context. An analytical reference makes long-sequence addressing errors visible.
#[test]
fn dense_4k_context_matches_analytic_reference_and_head_slices() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (m, heads, d) = (49152usize, 4usize, 128usize);
    let mut values = vec![0u16; m * heads * d];
    let one = f16::from_f32(1.).to_bits();
    for head in 0..heads {
        for t in 0..64 {
            values[(head * m + t) * d] = one;
        }
    }
    let q = g.data(bytes(&values));
    values.fill(0);
    for head in 0..heads {
        for t in 0..m {
            let band = t / (m / 3);
            values[(head * m + t) * d] = f16::from_f32((band as f32 - 1.) * 4.).to_bits();
        }
    }
    let k = g.data(bytes(&values));
    for head in 0..heads {
        for t in 0..m {
            let band = t / (m / 3);
            for ch in 0..d {
                values[(head * m + t) * d + ch] =
                    f16::from_f32(head as f32 * 0.5 + band as f32 * 0.25 + (ch % 4) as f32 * 0.125)
                        .to_bits();
            }
        }
    }
    let v = g.data(bytes(&values));
    drop(values);
    let (a, b) = (g.alloc(64 * heads * d * 2), g.alloc(64 * heads * d * 2));
    let shape = [m as u32, heads as u32, m as u32];
    let stored = [m as u32];
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "attention_group8_wide",
        &[&q, &k, &v, &a],
        &[&shape, &stored],
        size(1, heads),
        256,
        true,
    );
    g.finish(c)?;
    for start in (0..heads).step_by(2) {
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "attention_group8_head_slice",
            &[&q, &k, &v, &b],
            &[&shape, &stored, &[start as u32]],
            size(1, 2),
            256,
            true,
        );
        g.finish(c)?;
    }
    let read = |buf: &Buffer| unsafe {
        std::slice::from_raw_parts(buf.contents().cast::<u16>(), 64 * heads * d).to_vec()
    };
    let (a, b) = (read(&a), read(&b));
    assert_eq!(a, b);
    let weights = [
        (-4f64 / 128f64.sqrt()).exp(),
        1.,
        (4f64 / 128f64.sqrt()).exp(),
    ];
    let mean_band = (weights[1] + 2. * weights[2]) / weights.iter().sum::<f64>();
    let mut worst = 0f64;
    for t in 0..64 {
        for head in 0..heads {
            for ch in 0..d {
                let expected = head as f64 * 0.5 + mean_band * 0.25 + (ch % 4) as f64 * 0.125;
                let actual = f16::from_bits(a[(t * heads + head) * d + ch]).to_f32() as f64;
                worst = worst.max((expected - actual).abs());
            }
        }
    }
    assert!(worst <= 0.0015, "49k key context maximum error {worst}");
    eprintln!("4K context: 49152 keys, 64 queries/head, 4 heads, maximum absolute error {worst}");
    Ok(())
}

#[test]
fn sparse_head_slices_match_unsliced_output() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let m = 256usize;
    let heads = 2usize;
    let values: Vec<u16> = noise(321, m * heads * 128)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect();
    let q = g.data(bytes(&values));
    let k = g.data(bytes(&values));
    let v = g.data(bytes(&values));
    let mask = g.data(&vec![255u8; heads * (m / 64) * (m / 32)]);
    let order = g.data(bytes(&(0..m as u32).collect::<Vec<_>>()));
    let a = g.alloc(m * heads * 256);
    let b = g.alloc(m * heads * 256);
    let shape = [m as u32, heads as u32, m as u32];
    let stored = [m as u32];
    for spatial in [false, true] {
        let c = g.q.new_command_buffer();
        let mut buf = vec![&q, &k, &v, &a, &mask];
        if spatial {
            buf.push(&order);
        }
        g.dispatch(
            c,
            if spatial {
                "attention_sparse_spatial"
            } else {
                "attention_sparse_screened"
            },
            &buf,
            &[&shape, &stored],
            size(m / 64, heads),
            256,
            true,
        );
        g.finish(c)?;
        for head in 0..heads {
            let c = g.q.new_command_buffer();
            buf[3] = &b;
            g.dispatch(
                c,
                if spatial {
                    "attention_sparse_spatial_slice"
                } else {
                    "attention_sparse_screened_slice"
                },
                &buf,
                &[&shape, &stored, &[head as u32]],
                size(m / 64, 1),
                256,
                true,
            );
            g.finish(c)?;
        }
        assert_eq!(
            unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * heads * 128) },
            unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * heads * 128) }
        );
    }
    Ok(())
}
#[test]
fn region_mlp_similarity_checks_amplitude_and_direction() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (h, w) = (2usize, 4usize);
    let vals = [1., 1., 1., -1., 1., 1., 1., 2.];
    let input: Vec<u16> = vals
        .iter()
        .flat_map(|&v| std::iter::repeat_n(f16::from_f32(v).to_bits(), D))
        .collect();
    let x = g.data(bytes(&input));
    let out = g.alloc(8);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "region_mlp_similarity",
        &[&x, &out],
        &[&[w as u32, h as u32]],
        size(2, 1),
        32,
        true,
    );
    g.finish(c)?;
    let score = unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), 2) };
    assert_eq!(score, [1., -1.]);
    let (_, _, mass, _) = region_layout_filtered(h, w, [0.75, 0., 1., 1.], Some((score, 0.95)));
    assert_eq!(mass, [2., 0., 0., 0., 0.]);
    Ok(())
}
#[test]
fn region_merge_preserves_singletons_and_residuals() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (h, w) = (4usize, 8usize);
    let (map, reverse, mass, pos) = region_layout(h, w, [0., 0., 0.5, 1.]);
    assert_eq!(mass.len(), 20);
    assert_eq!(mass.iter().filter(|&&m| m == 2.).count(), 4);
    assert_eq!(pos.len(), 20);
    let original: Vec<u16> = (0..h * w * D)
        .map(|i| bf16::from_f32((i % 31) as f32 / 32.).to_bits())
        .collect();
    let x = g.data(bytes(&original));
    let mp = g.data(bytes(&map));
    let rev = g.data(bytes(&reverse));
    let mb = g.data(bytes(&mass));
    let y = g.alloc(mass.len() * D * 2);
    let initial = g.alloc(mass.len() * D * 2);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "region_merge_bf",
        &[&x, &mp, &y, &initial],
        &[&[mass.len() as u32]],
        size(mass.len() * D, 1),
        256,
        false,
    );
    g.finish(c)?;
    let got = unsafe { std::slice::from_raw_parts_mut(y.contents().cast::<u16>(), mass.len() * D) };
    let mut expected = original.clone();
    for r in 0..mass.len() {
        for d in 0..D {
            let v = map[r * 4..r * 4 + 4]
                .iter()
                .map(|&id| bf16::from_bits(original[id as usize * D + d]).to_f32())
                .sum::<f32>()
                * 0.25;
            assert_eq!(got[r * D + d], bf16::from_f32(v).to_bits());
            got[r * D + d] = bf16::from_f32(v + 0.125).to_bits();
        }
    }
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "region_restore_bf",
        &[&x, &rev, &y, &initial, &mb],
        &[&[(h * w) as u32]],
        size(h * w * D, 1),
        256,
        false,
    );
    g.finish(c)?;
    let start =
        unsafe { std::slice::from_raw_parts(initial.contents().cast::<u16>(), mass.len() * D) };
    for (i, v) in expected.iter_mut().enumerate() {
        let r = reverse[i / D] as usize;
        let j = r * D + i % D;
        *v = if mass[r] == 0. {
            got[j]
        } else {
            bf16::from_f32(
                bf16::from_bits(*v).to_f32() + bf16::from_bits(got[j]).to_f32()
                    - bf16::from_bits(start[j]).to_f32(),
            )
            .to_bits()
        };
    }
    assert_eq!(
        unsafe { std::slice::from_raw_parts(x.contents().cast::<u16>(), h * w * D) },
        expected
    );
    Ok(())
}
#[test]
fn region_weighted_attention_preserves_duplicate_mass() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let q = g.data(bytes(&vec![0u16; 128]));
    let k = g.data(bytes(&vec![0u16; 2 * 128]));
    let v: Vec<u16> = (0..2 * 128)
        .map(|i| f16::from_f32(if i < 128 { 1. } else { 6. }).to_bits())
        .collect();
    let v = g.data(bytes(&v));
    let mass = g.data(bytes(&[2f32, 0.]));
    let out = g.alloc(256);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "attention_region_weighted",
        &[&q, &k, &v, &out, &mass],
        &[&[1, 1, 2], &[2]],
        size(1, 1),
        256,
        true,
    );
    g.finish(c)?;
    assert!(
        unsafe { std::slice::from_raw_parts(out.contents().cast::<u16>(), 128) }
            .iter()
            .all(|&v| f16::from_bits(v).to_f32() == 2.)
    );
    Ok(())
}
#[test]
fn fractional_lift_is_orthogonal_and_matches_gpu() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    for (a, b) in [(2usize, 3usize), (3, 4), (4, 5), (5, 8), (3, 5), (2, 5)] {
        let p = lift_matrices(a, b, 0.75);
        for i in 0..a {
            for j in 0..a {
                let v = (0..b).map(|k| p[k * 8 + i] * p[k * 8 + j]).sum::<f32>();
                assert!((v - if i == j { 1. } else { 0. }).abs() < 1e-6);
            }
        }
        for y in 0..b {
            for x in 0..b {
                let proj = (0..a).map(|k| p[y * 8 + k] * p[x * 8 + k]).sum::<f32>();
                assert!((p[64 + y * 8 + x] - proj).abs() < 1e-6);
            }
        }
        // A 2D orthogonal projector plus its complement has identity
        // covariance, hence the added noise does not double-count modes.
        for y in 0..b {
            for x in 0..b {
                let row = (0..b)
                    .map(|k| p[64 + y * 8 + k] * p[64 + k * 8 + x])
                    .sum::<f32>();
                assert!((row - p[64 + y * 8 + x]).abs() < 1e-6);
            }
        }
        let (h, w) = (2 * b, 3 * b);
        let n = 16 * h * w;
        let low = noise(123, 16 * 2 * a * 3 * a);
        let z = noise(456, n);
        let lo = g.data(bytes(&low));
        let zn = g.data(bytes(&z));
        let hi = g.alloc(n * 4);
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "progressive_dct_lift",
            &[&lo, &zn, &hi],
            &[
                &[h as u32, w as u32, a as u32, b as u32],
                &p.map(f32::to_bits),
            ],
            size(n, 1),
            256,
            false,
        );
        g.finish(c)?;
        let got = unsafe { std::slice::from_raw_parts(hi.contents().cast::<f32>(), n) };
        for (i, &v) in got.iter().enumerate() {
            let (ch, y, x) = (i / (h * w), (i / w) % h, i % w);
            let mut signal = 0.;
            let mut detail = 0.;
            for u in 0..a {
                for t in 0..a {
                    signal += p[(y % b) * 8 + u]
                        * p[(x % b) * 8 + t]
                        * low[(ch * 2 * a + y / b * a + u) * 3 * a + x / b * a + t];
                }
            }
            for u in 0..b {
                for t in 0..b {
                    detail += p[64 + (y % b) * 8 + u]
                        * p[64 + (x % b) * 8 + t]
                        * z[(ch * h + y / b * b + u) * w + x / b * b + t];
                }
            }
            assert!((v - (p[128] * signal + p[129] * (z[i] - detail))).abs() < 5e-6);
        }
        let dc = (0..b)
            .map(|y| (0..a).map(|x| p[y * 8 + x]).sum::<f32>())
            .collect::<Vec<_>>();
        assert!(dc
            .iter()
            .all(|v| (*v - (a as f32 / b as f32).sqrt()).abs() < 1e-6));
    }
    Ok(())
}
#[test]
fn progressive_lift_preserves_cell_mean_and_adds_detail() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (h, w) = (8usize, 12usize);
    let n = 16 * h * w;
    let low = noise(123, n / 4);
    let z = noise(456, n);
    let lo = g.data(bytes(&low));
    let noise_buf = g.data(bytes(&z));
    let high = g.alloc(n * 4);
    let sigma = 0.75f32;
    let beta = 1. / (1. + sigma);
    let alpha = 2. * sigma * beta;
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "progressive_lift",
        &[&lo, &noise_buf, &high],
        &[&[h as u32, w as u32], &[beta.to_bits(), alpha.to_bits()]],
        size(n, 1),
        256,
        false,
    );
    g.finish(c)?;
    let got = unsafe { std::slice::from_raw_parts(high.contents().cast::<f32>(), n) };
    for channel in 0..16 {
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                let a = (channel * h + y) * w + x;
                let ids = [a, a + 1, a + w, a + w + 1];
                let mean = ids.iter().map(|&i| z[i]).sum::<f32>() * 0.25;
                let expected = beta * low[(channel * (h / 2) + y / 2) * (w / 2) + x / 2];
                assert!((ids.iter().map(|&i| got[i]).sum::<f32>() * 0.25 - expected).abs() < 1e-6);
                for i in ids {
                    assert!((got[i] - (expected + alpha * (z[i] - mean))).abs() < 1e-6);
                }
            }
        }
    }
    Ok(())
}
#[test]
fn final_local4_preserves_uniform_cell_mass_and_head_offsets() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (w, h) = (128usize, 8usize);
    let m = w * h;
    let q = g.data(bytes(&vec![f16::from_f32(0.125).to_bits(); m * D]));
    let k: Vec<u16> = (0..m * D)
        .map(|i| {
            let t = (i / 128) % m;
            let cell = t / w / 4 * (w / 4) + (t % w) / 4;
            f16::from_f32((cell as f32 - 31.) / 128.).to_bits()
        })
        .collect();
    let v: Vec<u16> = (0..m * D)
        .map(|i| {
            let t = (i / 128) % m;
            let cell = t / w / 4 * (w / 4) + (t % w) / 4;
            f16::from_f32(cell as f32 / 128. + (i / (m * 128)) as f32 / 32.).to_bits()
        })
        .collect();
    let (k, v) = (g.data(bytes(&k)), g.data(bytes(&v)));
    let (pk, pv) = (g.alloc(m * D / 8), g.alloc(m * D / 8));
    let (a, b) = (g.alloc(m * D * 2), g.alloc(m * D * 2));
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "pool_kv_4x4",
        &[&k, &v, &pk, &pv],
        &[&[w as u32, h as u32]],
        size(m * D / 16, 1),
        256,
        false,
    );
    g.dispatch(
        c,
        "attention_group8_wide",
        &[&q, &k, &v, &a],
        &[&[m as u32, H as u32, m as u32], &[m as u32]],
        size(m / 64, H),
        256,
        true,
    );
    g.finish(c)?;
    for radius in [0, 1, 4] {
        for head in (0..H).step_by(4) {
            let c = g.q.new_command_buffer();
            g.dispatch(
                c,
                "attention_local4_slice",
                &[&q, &pk, &pv, &b, &k, &v],
                &[
                    &[m as u32, H as u32, (m / 16) as u32],
                    &[(m / 16) as u32],
                    &[w as u32, radius, head as u32],
                ],
                size(m / 64, 4),
                256,
                true,
            );
            g.finish(c)?;
        }
        let x = unsafe { std::slice::from_raw_parts(a.contents().cast::<u16>(), m * D) };
        let y = unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), m * D) };
        assert!(x
            .iter()
            .zip(y)
            .all(
                |(&a, &b)| (f16::from_bits(a).to_f32() - f16::from_bits(b).to_f32()).abs() <= 0.001
            ));
    }
    Ok(())
}
#[test]
fn local4_nonuniform_cells_match_cpu_neighborhood() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (w, h) = (128usize, 12usize);
    let m = w * h;
    let kv: Vec<(u16, u16)> = (0..m)
        .map(|t| {
            let x = t % w;
            let y = t / w;
            (
                f16::from_f32(((x * 7 + y * 11) % 37) as f32 / 16. - 1.).to_bits(),
                f16::from_f32(((x * 13 + y * 3) % 29) as f32 / 16. - 0.5).to_bits(),
            )
        })
        .collect();
    let q = g.data(bytes(&vec![f16::from_f32(0.125).to_bits(); m * D]));
    let data = |i: usize| -> Vec<u16> {
        (0..m * D)
            .map(|j| {
                let z = kv[j / 128 % m];
                if i == 0 {
                    z.0
                } else {
                    z.1
                }
            })
            .collect()
    };
    let k = g.data(bytes(&data(0)));
    let v = g.data(bytes(&data(1)));
    let pk = g.alloc(m * D / 8);
    let pv = g.alloc(m * D / 8);
    let out = g.alloc(m * D * 2);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "pool_kv_4x4",
        &[&k, &v, &pk, &pv],
        &[&[w as u32, h as u32]],
        size(m * D / 16, 1),
        256,
        false,
    );
    g.finish(c)?;
    for radius in [0usize, 1, 4] {
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "attention_local4_slice",
            &[&q, &pk, &pv, &out, &k, &v],
            &[
                &[m as u32, H as u32, (m / 16) as u32],
                &[(m / 16) as u32],
                &[w as u32, radius as u32, 0],
            ],
            size(m / 64, 1),
            256,
            true,
        );
        g.finish(c)?;
        let actual = unsafe { std::slice::from_raw_parts(out.contents().cast::<u16>(), m * D) };
        for t in [0, 64, w * 4, w * 4 + 64, w * 11, w * 11 + 64] {
            let x = t % w / 4;
            let y = t / w / 4;
            let lx = x.saturating_sub(radius);
            let ly = y.saturating_sub(radius);
            let rx = (x + 16 + radius).min(w / 4);
            let ry = (y + 1 + radius).min(h / 4);
            let (mut sum, mut denom) = (0f64, 0f64);
            let weight = |k: f64| (k * 0.125 * 128f64.sqrt()).exp();
            for cy in 0..h / 4 {
                for cx in 0..w / 4 {
                    let local = (lx..rx).contains(&cx) && (ly..ry).contains(&cy);
                    let (mut sk, mut sv) = (0f32, 0f32);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let (kb, vb) = kv[(cy * 4 + dy) * w + cx * 4 + dx];
                            let k = f16::from_bits(kb).to_f32();
                            let v = f16::from_bits(vb).to_f32();
                            sk += k;
                            sv += v;
                            if local {
                                let a = weight(k as f64);
                                sum += a * v as f64;
                                denom += a;
                            }
                        }
                    }
                    if !local {
                        let k = f16::from_f32(sk / 16.).to_f32() as f64;
                        let v = f16::from_f32(sv / 16.).to_f32() as f64;
                        let a = 16. * weight(k);
                        sum += a * v;
                        denom += a;
                    }
                }
            }
            let expected = sum / denom;
            let got = f16::from_bits(actual[t * D]).to_f32() as f64;
            assert!(
                (got - expected).abs() < 0.001,
                "radius={radius} row={t} got={got} expected={expected}"
            );
        }
    }
    Ok(())
}
#[test]
fn hybrid_preserves_constant_key_mass() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (w, h) = (16usize, 16usize);
    let m = w * h;
    let k = g.data(bytes(&vec![f16::from_f32(0.25).to_bits(); m * D]));
    let q = g.data(bytes(&vec![f16::from_f32(0.5).to_bits(); m * D]));
    let values: Vec<u16> = (0..m * D)
        .map(|i| f16::from_f32(((i / 128) % m) as f32 / 256.).to_bits())
        .collect();
    let v = g.data(bytes(&values));
    let (pk, pv) = (g.alloc(m * D / 2), g.alloc(m * D / 2));
    let y = g.alloc(m * D * 2);
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "pool_kv_2x2",
        &[&k, &v, &pk, &pv],
        &[&[w as u32, h as u32]],
        size(m * D / 4, 1),
        256,
        false,
    );
    g.dispatch(
        c,
        "attention_hybrid",
        &[&q, &pk, &pv, &y, &k, &v],
        &[
            &[m as u32, H as u32, (m / 4) as u32],
            &[(m / 4) as u32],
            &[w as u32, 1],
        ],
        size(m.div_ceil(64), H),
        256,
        true,
    );
    g.finish(c)?;
    let out = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * D) };
    let expected = f16::from_f32(255. / 512.).to_bits();
    assert!(
        out.iter().all(|&x| x == expected),
        "hybrid multiplicity mismatch"
    );
    Ok(())
}
#[test]
fn spatial_pool_matches_cpu() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    let (w, h) = (6usize, 4usize);
    let m = w * h;
    let make = |offset: usize| -> Vec<u16> {
        (0..m * D)
            .map(|i| f16::from_f32(((i + offset) % 173) as f32 / 64. - 1.).to_bits())
            .collect()
    };
    let (k, v) = (make(0), make(11));
    let (kb, vb) = (g.data(bytes(&k)), g.data(bytes(&v)));
    let (pk, pv) = (g.alloc(m * D / 2), g.alloc(m * D / 2));
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "pool_kv_2x2",
        &[&kb, &vb, &pk, &pv],
        &[&[w as u32, h as u32]],
        size(m * D / 4, 1),
        256,
        false,
    );
    g.finish(c)?;
    for (input, output) in [(&k, &pk), (&v, &pv)] {
        let out = unsafe { std::slice::from_raw_parts(output.contents().cast::<u16>(), m * D / 4) };
        for head in 0..H {
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    for d in 0..128 {
                        let a = ((head * m + y * 2 * w + x * 2) * 128) + d;
                        let z = [a, a + 128, a + w * 128, a + (w + 1) * 128]
                            .iter()
                            .map(|&i| f16::from_bits(input[i]).to_f32())
                            .sum::<f32>()
                            * 0.25;
                        assert_eq!(
                            out[(head * m / 4 + y * w / 2 + x) * 128 + d],
                            f16::from_f32(z).to_bits()
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

use super::*;

#[test]
fn quantized_fused_epilogues_match_unfused() -> Result<()> {
    let g = Gpu::new_for("dit")?;
    // Partial M/N tiles and multiple quantization groups.
    let (m, n, k) = (137usize, 80usize, 128usize);
    let input: Vec<u16> = (0..m * k)
        .map(|i| f16::from_f32(((i * 13 % 31) as f32 - 15.) / 64.).to_bits())
        .collect();
    let weights: Vec<u16> = (0..n * k)
        .map(|i| bf16::from_f32(((i * 17 % 29) as f32 - 14.) / 32.).to_bits())
        .collect();
    let a = g.data(bytes(&input));
    let w = g.data(bytes(&weights));
    let lut = g.data(bytes(&gelu_lut()));
    let mut modv = vec![0u16; 3 * n];
    for i in 0..n {
        modv[2 * n + i] = bf16::from_f32((i % 7) as f32 / 8. - 0.25).to_bits();
    }
    let modb = g.data(bytes(&modv));
    let initial: Vec<u16> = (0..m * n)
        .map(|i| bf16::from_f32((i % 19) as f32 / 16. - 0.5).to_bits())
        .collect();
    let shape = [m as u32, n as u32, k as u32];
    for bits in [4, 8] {
        let q = g.alloc(n * k * bits / 8);
        let scales = g.alloc(n * k / 64 * 2);
        let offsets = g.alloc(n * k / 64 * 2);
        let c = g.q.new_command_buffer();
        if bits == 4 {
            g.dispatch(
                c,
                "quantize_i4",
                &[&w, &q, &scales, &offsets],
                &[],
                size(n * k / 64, 1),
                32,
                true,
            );
        } else {
            g.dispatch(
                c,
                "quantize_i8",
                &[&w, &q, &scales],
                &[],
                size(n * k / 64, 1),
                32,
                true,
            );
        }
        g.finish(c)?;
        let raw = g.alloc(m * n * 2);
        let c = g.q.new_command_buffer();
        if bits == 4 {
            g.dispatch(
                c,
                "gemm_i4",
                &[&a, &q, &raw, &scales, &offsets],
                &[&shape],
                size(n.div_ceil(64), m.div_ceil(64)),
                128,
                true,
            );
        } else {
            g.dispatch(
                c,
                "gemm_i8",
                &[&a, &q, &raw, &scales],
                &[&shape],
                size(n.div_ceil(64), m.div_ceil(64)),
                128,
                true,
            );
        }
        g.finish(c)?;
        let ref_res = g.data(bytes(&initial));
        let ref_gelu = g.alloc(m * n * 2);
        let raw_words = unsafe { std::slice::from_raw_parts(raw.contents().cast::<u16>(), m * n) };
        let gelu_words = gelu_lut();
        let expected: Vec<u16> = raw_words.iter().map(|&v| gelu_words[v as usize]).collect();
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "residual",
            &[&ref_res, &raw, &modb],
            &[&[m as u32, n as u32]],
            size(m * n, 1),
            256,
            false,
        );
        g.finish(c)?;
        let expected_res =
            unsafe { std::slice::from_raw_parts(ref_res.contents().cast::<u16>(), m * n) };
        let offs = if bits == 4 { &offsets } else { &scales };
        for large in [false, true] {
            let suffix = if large { "_large" } else { "" };
            let rows = if large { 128 } else { 64 };
            let threads = if large { 256 } else { 128 };
            let grid = size(n.div_ceil(64), m.div_ceil(rows));
            let res = g.data(bytes(&initial));
            let c = g.q.new_command_buffer();
            g.dispatch(
                c,
                &format!("gemm_i{bits}_gelu{suffix}"),
                &[&a, &q, &ref_gelu, &scales, offs, &lut],
                &[&shape],
                grid,
                threads,
                true,
            );
            g.dispatch(
                c,
                &format!("gemm_i{bits}_residual{suffix}"),
                &[&a, &q, &res, &scales, offs, &modb],
                &[&shape],
                grid,
                threads,
                true,
            );
            g.finish(c)?;
            assert_eq!(
                unsafe { std::slice::from_raw_parts(ref_gelu.contents().cast::<u16>(), m * n) },
                expected.as_slice(),
                "GELU bits={bits} large={large}"
            );
            assert_eq!(
                unsafe { std::slice::from_raw_parts(res.contents().cast::<u16>(), m * n) },
                expected_res,
                "residual bits={bits} large={large}"
            );
        }
    }
    Ok(())
}
#[test]
fn seed_list_validation() {
    assert_eq!(
        parse_seeds("0,42,18446744073709551615").unwrap(),
        vec![0, 42, u64::MAX]
    );
    for bad in ["", "1,", "1,1", "-1", "18446744073709551616"] {
        assert!(parse_seeds(bad).is_err(), "{bad}");
    }
    assert!(parse_seeds(&(0..33).map(|x| x.to_string()).collect::<Vec<_>>().join(",")).is_err());
}
#[test]
fn native_noise_is_finite_and_deterministic() {
    let a = noise(42117, 32768);
    assert_eq!(a, noise(42117, 32768));
    assert_ne!(a, noise(42118, 32768));
    assert!(a.iter().all(|x| x.is_finite()));
    let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
    let rms = (a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
    assert!(mean.abs() < 0.03 && (rms - 1.0).abs() < 0.03);
}
