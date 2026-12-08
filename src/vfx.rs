// Region-directed linear-light bloom. No model, MPS, MLX or Python dependency.
use super::*;
use std::io::BufReader;
fn regions(scene: &Value, key: &str) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; 64];
    // Unused ellipses are safely outside the normalized image.
    for i in 0..16 {
        out[i * 4] = -10.;
        out[i * 4 + 1] = -10.;
        out[i * 4 + 2] = 0.001;
        out[i * 4 + 3] = 0.001;
    }
    let Some(a) = scene.get(key) else {
        return Ok(out);
    };
    let a = a.as_array().context("regions must be an array")?;
    ensure!(a.len() <= 16, "at most 16 regions");
    for (i, r) in a.iter().enumerate() {
        let r = r.as_array().context("region must be [cx,cy,rx,ry]")?;
        ensure!(r.len() == 4, "region must have 4 values");
        for j in 0..4 {
            let x = r[j].as_f64().context("region must be numeric")?;
            ensure!(
                x.is_finite()
                    && (if j < 2 {
                        (0. ..=1.).contains(&x)
                    } else {
                        (0.001..=2.).contains(&x)
                    }),
                "invalid ellipse"
            );
            out[4 * i + j] = x as f32;
        }
    }
    Ok(out)
}
fn weights(sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.).ceil() as usize;
    let mut a: Vec<f32> = (0..=r)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let sum = a[0] + 2. * a[1..].iter().sum::<f32>();
    for v in &mut a {
        *v /= sum;
    }
    a
}
pub fn finish(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 3,
        "usage: finish INPUT.png SCENE.json OUTPUT.png"
    );
    ensure!(!Path::new(&args[2]).exists(), "output already exists");
    let started = Instant::now();
    let scene: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let number = |k: &str, default: f32, min: f32, max: f32| -> Result<f32> {
        let x = match scene.get(k) {
            None => default,
            Some(v) => v.as_f64().context("invalid numeric parameter")? as f32,
        };
        ensure!(x.is_finite() && x >= min && x <= max, "invalid {k}");
        Ok(x)
    };
    let threshold = number("threshold", 0.65, 0., 0.79)?;
    let strength = number("strength", 0.5, 0., 3.)?;
    let near = number("near_sigma", 2., 0.5, 16.)?;
    let far = number("far_sigma", 9., 0.5, 32.)?;
    let emission = regions(&scene, "emission")?;
    let protect = regions(&scene, "protect")?;
    let mut reader = png::Decoder::new(BufReader::new(fs::File::open(&args[0])?)).read_info()?;
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    ensure!(
        w > 0 && h > 0 && w <= 8192 && h <= 8192,
        "unsupported image dimensions"
    );
    ensure!(
        reader.info().bit_depth == png::BitDepth::Eight
            && reader.info().color_type == png::ColorType::Rgb,
        "finish requires 8-bit RGB PNG"
    );
    let mut rgb = vec![0; reader.output_buffer_size().context("PNG size overflow")?];
    reader.next_frame(&mut rgb)?;
    ensure!(rgb.len() == w * h * 3, "RGB length");
    let rgba: Vec<u8> = rgb
        .chunks_exact(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    let g = Gpu::new_for("vfx")?;
    let src = g.data(&rgba);
    let dst = g.alloc(rgba.len());
    let (lw, lh) = (w.div_ceil(4), h.div_ceil(4));
    let shape = [w as u32, h as u32, lw as u32, lh as u32];
    let (low, temp, narrow, wide) = (
        g.alloc(lw * lh * 16),
        g.alloc(lw * lh * 16),
        g.alloc(lw * lh * 16),
        g.alloc(lw * lh * 16),
    );
    let e = g.data(bytes(&emission));
    let p = g.data(bytes(&protect));
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "fx_extract",
        &[&src, &low, &e],
        &[&shape, &[threshold.to_bits()]],
        size(lw * lh, 1),
        256,
        false,
    );
    for (sigma, out) in [(near, &narrow), (far, &wide)] {
        let a = weights(sigma);
        let r = a.len() - 1;
        let b = g.data(bytes(&a));
        for axis in 0..2 {
            g.dispatch(
                c,
                "fx_blur",
                &[
                    if axis == 0 { &low } else { &temp },
                    if axis == 0 { &temp } else { out },
                    &b,
                ],
                &[&[lw as u32, lh as u32, r as u32, axis]],
                size(lw * lh, 1),
                256,
                false,
            );
        }
    }
    g.dispatch(
        c,
        "fx_composite",
        &[&src, &dst, &narrow, &wide, &p],
        &[&shape, &[strength.to_bits()]],
        size(w * h, 1),
        256,
        false,
    );
    let metal_bytes = g.d.current_allocated_size();
    g.finish(c)?;
    let out = unsafe { std::slice::from_raw_parts(dst.contents().cast::<u8>(), w * h * 4) };
    for (dst, src) in rgb.chunks_exact_mut(3).zip(out.chunks_exact(4)) {
        dst.copy_from_slice(&src[..3]);
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&rgb)?;
    println!(
        "{}",
        json!({"width":w,"height":h,"wall_seconds":started.elapsed().as_secs_f64(),"gpu_ms":g.gpu_ms.get(),"metal_allocated_bytes":metal_bytes,"memory":memory_report(),"png_bytes":fs::metadata(&args[2])?.len(),"scene":scene})
    );
    Ok(())
}
