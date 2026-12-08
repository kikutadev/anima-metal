//! Native latent crop and pixel-space feathered patch, without VAE re-encoding.
use super::*;
use std::io::{BufReader, Write};
fn rect(args: &[String]) -> Result<[usize; 4]> {
    ensure!(args.len() == 4, "expected x y width height");
    Ok([
        args[0].parse()?,
        args[1].parse()?,
        args[2].parse()?,
        args[3].parse()?,
    ])
}
fn contained(w: usize, h: usize, r: [usize; 4]) -> bool {
    let [x, y, rw, rh] = r;
    rw > 0 && rh > 0 && x <= w && y <= h && rw <= w - x && rh <= h - y
}
fn crop(raw: &[u8], w: usize, h: usize, r: [usize; 4]) -> Result<Vec<u8>> {
    ensure!(
        valid_image_extent(w, h)
            && w % 16 == 0
            && h % 16 == 0
            && contained(w, h, r)
            && r.iter().all(|v| v % 16 == 0),
        "invalid aligned latent crop"
    );
    ensure!(raw.len() == w * h, "invalid latent byte length");
    let [x, y, rw, rh] = r.map(|v| v / 8);
    let (w, h) = (w / 8, h / 8);
    let mut out = Vec::with_capacity(rw * rh * 64);
    for ch in 0..16 {
        for row in y..y + rh {
            let i = (ch * w * h + row * w + x) * 4;
            out.extend_from_slice(&raw[i..i + rw * 4]);
        }
    }
    Ok(out)
}
pub fn latent_crop(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 8,
        "usage: latent-crop INPUT.f32 W H X Y CROP_W CROP_H OUTPUT.f32"
    );
    let start = Instant::now();
    let w = args[1].parse()?;
    let h = args[2].parse()?;
    let r = rect(&args[3..7])?;
    let out = crop(&fs::read(&args[0])?, w, h, r)?;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[7])?
        .write_all(&out)?;
    println!(
        "{}",
        json!({"crop":r,"bytes":out.len(),"wall_seconds":start.elapsed().as_secs_f64(),"memory":memory_report()})
    );
    Ok(())
}
fn read_rgb(p: &str) -> Result<(usize, usize, Vec<u8>)> {
    let mut reader = png::Decoder::new(BufReader::new(fs::File::open(p)?)).read_info()?;
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    ensure!(
        w > 0
            && h > 0
            && w <= 8192
            && h <= 8192
            && reader.info().bit_depth == png::BitDepth::Eight
            && reader.info().color_type == png::ColorType::Rgb,
        "expected RGB8 PNG up to 8192 per side"
    );
    let mut rgb = vec![0; reader.output_buffer_size().context("PNG size overflow")?];
    reader.next_frame(&mut rgb)?;
    ensure!(rgb.len() == w * h * 3, "RGB length mismatch");
    Ok((w, h, rgb))
}
fn patch(
    base: &mut [u8],
    w: usize,
    h: usize,
    local: &[u8],
    pw: usize,
    ph: usize,
    x: usize,
    y: usize,
    r: [usize; 4],
    fade: usize,
) -> Result<usize> {
    ensure!(
        contained(w, h, [x, y, pw, ph])
            && contained(pw, ph, r)
            && fade <= r[2].min(r[3]) / 2
            && base.len() == w * h * 3
            && local.len() == pw * ph * 3,
        "invalid patch geometry"
    );
    let [rx, ry, rw, rh] = r;
    let mut changed = 0;
    for j in 0..rh {
        for i in 0..rw {
            let d = i.min(rw - 1 - i).min(j.min(rh - 1 - j));
            let a = if fade == 0 {
                1.
            } else {
                (d as f32 / fade as f32).min(1.)
            };
            let a = a * a * (3. - 2. * a);
            if a == 0. {
                continue;
            }
            let src = ((ry + j) * pw + rx + i) * 3;
            let dst = ((y + ry + j) * w + x + rx + i) * 3;
            let before = [base[dst], base[dst + 1], base[dst + 2]];
            for c in 0..3 {
                base[dst + c] =
                    (base[dst + c] as f32 * (1. - a) + local[src + c] as f32 * a).round() as u8;
            }
            changed += usize::from(before != base[dst..dst + 3]);
        }
    }
    Ok(changed)
}
pub fn patch_rgb(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 10,
        "usage: patch-rgb BASE.png PATCH.png X Y LOCAL_X LOCAL_Y W H FADE OUTPUT.png"
    );
    let start = Instant::now();
    let (w, h, mut base) = read_rgb(&args[0])?;
    let (pw, ph, local) = read_rgb(&args[1])?;
    let x = args[2].parse()?;
    let y = args[3].parse()?;
    let r = rect(&args[4..8])?;
    let fade = args[8].parse()?;
    let changed = patch(&mut base, w, h, &local, pw, ph, x, y, r, fade)?;
    let f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[9])?;
    let mut enc = png::Encoder::new(f, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&base)?;
    println!(
        "{}",
        json!({"width":w,"height":h,"patch":[x,y,pw,ph],"local_roi":r,"fade":fade,"changed_pixels":changed,"wall_seconds":start.elapsed().as_secs_f64(),"memory":memory_report(),"png_bytes":fs::metadata(&args[9])?.len()})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crop_channel_order_and_bounds() {
        let raw: Vec<u8> = (0..32 * 32).map(|i| (i / 4 % 251) as u8).collect();
        let out = crop(&raw, 32, 32, [16, 0, 16, 16]).unwrap();
        assert_eq!(out.len(), 256);
        for c in 0..16 {
            for y in 0..2 {
                assert_eq!(
                    &out[(c * 4 + y * 2) * 4..(c * 4 + y * 2 + 2) * 4],
                    &raw[(c * 16 + y * 4 + 2) * 4..(c * 16 + y * 4 + 4) * 4]
                );
            }
        }
        assert!(crop(&raw, 32, 32, [32, 0, 16, 16]).is_err());
    }
    #[test]
    fn patch_preserves_outside_and_fades() {
        let mut a = vec![0; 10 * 10 * 3];
        let b = vec![255; 6 * 6 * 3];
        let n = patch(&mut a, 10, 10, &b, 6, 6, 2, 2, [0, 0, 6, 6], 2).unwrap();
        assert_eq!(n, 16);
        for y in 0..10 {
            for x in 0..10 {
                let v = a[(y * 10 + x) * 3];
                if !(3..7).contains(&x) || !(3..7).contains(&y) {
                    assert_eq!(v, 0);
                } else if (4..6).contains(&x) && (4..6).contains(&y) {
                    assert_eq!(v, 255);
                } else {
                    assert_eq!(v, 128);
                }
            }
        }
    }
}
