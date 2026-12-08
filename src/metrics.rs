use super::*;

pub(crate) fn memory_report() -> Value {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let rss = if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            Some(usage.ru_maxrss as u64)
        } else {
            None
        };
        let footprint = if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        ) == 0
        {
            Some(info.ri_lifetime_max_phys_footprint)
        } else {
            None
        };
        json!({"peak_rss_bytes":rss,"peak_physical_footprint_bytes":footprint})
    }
}

/// Measure structure after removing each latent channel's spatial mean.
/// Adjacent products are normalized by the mean centered variance, not
/// an image quality score. Flat latents have no defined correlation.
pub(crate) fn latent_structure(values: &[f32], h: usize, w: usize) -> Result<Value> {
    ensure!(
        h > 0 && w > 0 && values.len() == 16 * h * w,
        "invalid latent shape"
    );
    let area = h * w;
    let mut variance = 0f64;
    let mut cross_x = 0f64;
    let mut cross_y = 0f64;
    for plane in values.chunks_exact(area) {
        let mean = plane.iter().map(|&x| x as f64).sum::<f64>() / area as f64;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let v = plane[i] as f64 - mean;
                variance += v * v;
                if x + 1 < w {
                    cross_x += v * (plane[i + 1] as f64 - mean);
                }
                if y + 1 < h {
                    cross_y += v * (plane[i + w] as f64 - mean);
                }
            }
        }
    }
    let variance = variance / values.len() as f64;
    let x = (w > 1 && variance > 0.).then(|| cross_x / (16 * h * (w - 1)) as f64 / variance);
    let y = (h > 1 && variance > 0.).then(|| cross_y / (16 * (h - 1) * w) as f64 / variance);
    Ok(json!({"centered_std":variance.sqrt(),"adjacent_x":x,"adjacent_y":y}))
}

/// Inspect a saved channel-major FP32 latent without a model or GPU.
pub(crate) fn inspect_latent(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 3,
        "usage: anima-metal inspect-latent INPUT.f32 WIDTH HEIGHT"
    );
    let (w, h) = (args[1].parse::<usize>()?, args[2].parse::<usize>()?);
    config::validate_dimensions(w, h, 1)?;
    let file = fs::File::open(&args[0])?;
    ensure!(
        file.metadata()?.len() == (w * h) as u64,
        "latent byte count must equal width times height"
    );
    let raw = unsafe { Mmap::map(&file)? };
    let values: Vec<_> = raw
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    ensure!(values.iter().all(|x| x.is_finite()), "nonfinite latent");
    let rms =
        (values.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / values.len() as f64).sqrt();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"width":w,"height":h,"latent_rms":rms,"latent_structure":latent_structure(&values,h/8,w/8)?})
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn latent_structure_separates_flat_and_alternating_detail() -> Result<()> {
        let flat = latent_structure(&vec![3.; 16 * 4 * 4], 4, 4)?;
        assert_eq!(flat["centered_std"], 0.);
        assert!(flat["adjacent_x"].is_null());
        let a: Vec<f32> = (0..16 * 4 * 4)
            .map(|i| (i / 16) as f32 + if i % 2 == 0 { -1. } else { 1. })
            .collect();
        let r = latent_structure(&a, 4, 4)?;
        assert_eq!(r["centered_std"], 1.);
        assert_eq!(r["adjacent_x"], -1.);
        assert_eq!(r["adjacent_y"], 1.);
        assert!(latent_structure(&a, 4, 8).is_err());
        Ok(())
    }
}
