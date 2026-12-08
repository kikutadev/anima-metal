use super::*;

pub(crate) fn rope(h: usize, w: usize) -> (Vec<f32>, Vec<f32>) {
    rope_at_reference(h, w, 0)
}
pub(crate) fn rope_at_reference(h: usize, w: usize, reference: usize) -> (Vec<f32>, Vec<f32>) {
    rope_at_sigma(h, w, reference, 1.)
}
pub(crate) fn rope_at_sigma(
    h: usize,
    w: usize,
    reference: usize,
    sigma: f32,
) -> (Vec<f32>, Vec<f32>) {
    let scale = if reference == 0 {
        1.
    } else {
        (reference as f32 / (16. * ((h * w) as f32).sqrt())).min(1.)
    };
    let base = 10000f32 * 4f32.powf(42. / 40.);
    let freq: Vec<_> = (0..21)
        .map(|i| 1. / base.powf((2 * i) as f32 / 42.))
        .collect();
    let scales: Vec<_> = freq
        .iter()
        .map(|&f| {
            let turns = f * (reference as f32 / 16.) / std::f32::consts::TAU;
            let local = ((turns - 2.) / 14.).clamp(0., 1.);
            scale + (1. - scale) * (1. - sigma.clamp(0., 1.).powi(2)) * local
        })
        .collect();
    let mut c = Vec::with_capacity(h * w * 64);
    let mut s = Vec::with_capacity(h * w * 64);
    for y in 0..h {
        for x in 0..w {
            for j in 0..64 {
                let a = if j < 22 {
                    0.
                } else if j < 43 {
                    (y as f32 * scales[j - 22]) * freq[j - 22]
                } else {
                    (x as f32 * scales[j - 43]) * freq[j - 43]
                };
                c.push(a.cos());
                s.push(a.sin());
            }
        }
    }
    (c, s)
}
pub(crate) fn time_embedding(sigma: f32) -> Vec<u16> {
    let mut v = vec![0; D];
    for i in 0..D / 2 {
        let a = sigma * (-10000f32.ln() * i as f32 / (D / 2) as f32).exp();
        v[i] = bf16::from_f32(a.cos()).to_bits();
        v[D / 2 + i] = bf16::from_f32(a.sin()).to_bits();
    }
    v
}
pub(crate) fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed;
    let mut uniform = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / 9007199254740992.
    };
    let mut a = Vec::with_capacity(n);
    while a.len() < n {
        let r = (-2. * uniform().ln()).sqrt();
        let t = std::f64::consts::TAU * uniform();
        a.push((r * t.cos()) as f32);
        if a.len() < n {
            a.push((r * t.sin()) as f32)
        }
    }
    a
}
pub(crate) fn simple_sigmas(steps: usize) -> Vec<f32> {
    let mut v: Vec<_> = (0..steps)
        .map(|i| {
            let t = (1000 - i * 1000 / steps) as f32 / 1000.;
            3. * t / (1. + 2. * t)
        })
        .collect();
    v.push(0.);
    v
}
// E embeds the first a orthonormal cosine modes in a b-point grid.
pub(crate) fn lift_matrices(a: usize, b: usize, sigma: f32) -> [f32; 130] {
    let basis = |n: usize, k: usize, x: usize| -> f64 {
        let scale = if k == 0 {
            (1. / n as f64).sqrt()
        } else {
            (2. / n as f64).sqrt()
        };
        scale * (std::f64::consts::PI * (x as f64 + 0.5) * k as f64 / n as f64).cos()
    };
    let mut p = [0.; 130];
    for y in 0..b {
        for x in 0..a {
            p[y * 8 + x] = (0..a).map(|k| basis(b, k, y) * basis(a, k, x)).sum::<f64>() as f32;
        }
    }
    for y in 0..b {
        for x in 0..b {
            p[64 + y * 8 + x] = (0..a).map(|k| basis(b, k, y) * basis(b, k, x)).sum::<f64>() as f32;
        }
    }
    let ratio = b as f32 / a as f32;
    let beta = 1. / (1. + (ratio - 1.) * sigma);
    p[128] = ratio * beta;
    p[129] = ratio * sigma * beta;
    p
}
// Layout is fixed for the selected final-step block span. Retain singleton
// tokens in raster order within each 2x2 cell; average only outside ROI.
pub(crate) fn region_layout(
    h: usize,
    w: usize,
    roi: [f32; 4],
) -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<(f32, f32)>) {
    region_layout_filtered(h, w, roi, None)
}
pub(crate) fn region_layout_filtered(
    h: usize,
    w: usize,
    roi: [f32; 4],
    filter: Option<(&[f32], f32)>,
) -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<(f32, f32)>) {
    let mut map = Vec::new();
    let mut reverse = vec![0; h * w];
    let mut mass = Vec::new();
    let mut pos = Vec::new();
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let ids = [
                y * w + x,
                y * w + x + 1,
                (y + 1) * w + x,
                (y + 1) * w + x + 1,
            ];
            let protect = (x as f32 / w as f32) < roi[2]
                && ((x + 2) as f32 / w as f32) > roi[0]
                && (y as f32 / h as f32) < roi[3]
                && ((y + 2) as f32 / h as f32) > roi[1];
            let protect = protect
                || filter.is_some_and(|(scores, threshold)| {
                    scores[y / 2 * (w / 2) + x / 2] < threshold
                        || !scores[y / 2 * (w / 2) + x / 2].is_finite()
                });
            if protect {
                for i in ids {
                    reverse[i] = mass.len() as u32;
                    map.extend([i as u32; 4]);
                    mass.push(0.);
                    pos.push(((i / w) as f32, (i % w) as f32));
                }
            } else {
                for i in ids {
                    reverse[i] = mass.len() as u32;
                }
                map.extend(ids.map(|i| i as u32));
                mass.push(2.);
                pos.push((y as f32 + 0.5, x as f32 + 0.5));
            }
        }
    }
    (map, reverse, mass, pos)
}
pub(crate) fn region_rope(pos: &[(f32, f32)]) -> (Vec<f32>, Vec<f32>) {
    let base = 10000f32 * 4f32.powf(42. / 40.);
    let freq: Vec<_> = (0..21)
        .map(|i| 1. / base.powf((2 * i) as f32 / 42.))
        .collect();
    let mut c = Vec::with_capacity(pos.len() * 64);
    let mut s = Vec::with_capacity(pos.len() * 64);
    for &(y, x) in pos {
        for j in 0..64 {
            let a = if j < 22 {
                0.
            } else if j < 43 {
                y * freq[j - 22]
            } else {
                x * freq[j - 43]
            };
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    (c, s)
}
// 8x8 Morton tile: first 8 entries cover 4x2, first 32 cover 8x4.
pub(crate) fn spatial_order(h: usize, w: usize) -> (Vec<u32>, Vec<u32>) {
    let mut map = vec![0; h * w];
    let mut inverse = vec![0; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut z = 0;
            for b in 0..3 {
                z |= ((x >> b) & 1) << (2 * b);
                z |= ((y >> b) & 1) << (2 * b + 1);
            }
            let packed = ((y / 8) * (w / 8) + x / 8) * 64 + z;
            map[y * w + x] = packed as u32;
            inverse[packed] = (y * w + x) as u32;
        }
    }
    (map, inverse)
}
