//! Whole-frame frequency anchor for a 2x latent refinement.
use super::*;
use std::io::Write;
pub fn apply(
    g: &Gpu,
    source: &[u8],
    high: &Buffer,
    w: usize,
    h: usize,
    strength: f32,
) -> Result<()> {
    ensure!(
        w >= 16
            && h >= 16
            && w % 16 == 0
            && h % 16 == 0
            && w <= 2048
            && h <= 2048
            && source.len() == w * h
            && high.length() >= (4 * w * h) as u64
            && strength.is_finite()
            && (0. ..=1.).contains(&strength),
        "invalid 2x anchor geometry or strength"
    );
    if strength == 0. {
        return Ok(());
    }
    let src = g.data(source);
    let delta = g.alloc(source.len());
    let shape = [(w / 8) as u32, (h / 8) as u32];
    let c = g.q.new_command_buffer();
    g.dispatch(
        c,
        "anchor_residual",
        &[&src, high, &delta],
        &[&shape],
        size(w * h / 4, 1),
        256,
        false,
    );
    g.dispatch(
        c,
        "anchor_apply",
        &[&delta, high],
        &[&shape, &[strength.to_bits()]],
        size(w * h, 1),
        256,
        false,
    );
    g.finish(c)?;
    Ok(())
}
pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 6,
        "usage: anchor-latent SOURCE.f32 W H HIGH.f32 STRENGTH OUTPUT.f32"
    );
    let t = Instant::now();
    let w: usize = args[1].parse()?;
    let h: usize = args[2].parse()?;
    let strength: f32 = args[4].parse()?;
    let src = fs::read(&args[0])?;
    let hi = fs::read(&args[3])?;
    ensure!(
        w <= 2048 && h <= 2048 && hi.len() == 4 * w * h,
        "high latent byte length mismatch"
    );
    ensure!(
        src.chunks_exact(4)
            .chain(hi.chunks_exact(4))
            .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
        "nonfinite latent"
    );
    let g = Gpu::new_for("dit")?;
    let buf = g.data(&hi);
    let start = Instant::now();
    apply(&g, &src, &buf, w, h, strength)?;
    let seconds = start.elapsed().as_secs_f64();
    let out = unsafe { std::slice::from_raw_parts(buf.contents().cast::<u8>(), hi.len()) };
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[5])?
        .write_all(out)?;
    println!(
        "{}",
        json!({"width":2*w,"height":2*h,"strength":strength,"anchor_seconds":seconds,"wall_seconds":t.elapsed().as_secs_f64(),"memory":memory_report()})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anchor_preserves_alternating_detail_and_moves_mean() -> Result<()> {
        let g = Gpu::new_for("dit")?;
        let (w, h) = (32, 32);
        let source = vec![2f32; w * h / 4];
        let hi: Vec<f32> = (0..w * h)
            .map(|i| if i % 2 == 0 { 0.5 } else { 1.5 })
            .collect();
        let b = g.data(bytes(&hi));
        apply(&g, bytes(&source), &b, w, h, 0.)?;
        assert_eq!(
            unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), hi.len()) },
            hi
        );
        apply(&g, bytes(&source), &b, w, h, 0.5)?;
        let out = unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), hi.len()) };
        assert!(out.iter().zip(hi).all(|(x, y)| *x == y + 0.5));
        Ok(())
    }
}
