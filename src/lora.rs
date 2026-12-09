// Native load-time LoRA folding. Only conventional DiT block adapters.
use super::*;
use safetensors::tensor::TensorView;
pub(crate) struct AdapterSet(Vec<Adapter>);
impl AdapterSet {
    pub fn load(specs: &[(String, f32)], base: &SafeTensors) -> Result<Self> {
        Ok(Self(
            specs
                .iter()
                .map(|(p, s)| Adapter::load(Path::new(p), *s, base))
                .collect::<Result<_>>()?,
        ))
    }
    pub fn report(&self) -> Result<Value> {
        Ok(json!(self
            .0
            .iter()
            .map(Adapter::report)
            .collect::<Result<Vec<_>>>()?))
    }
    pub fn fold(&self, g: &Gpu, key: &str, t: &TensorView, fp16: bool) -> Result<Option<Buffer>> {
        let mut selected = Vec::new();
        for a in &self.0 {
            if a.targets.contains_key(key) {
                a.visited.borrow_mut().insert(key.to_owned());
                if a.scale != 0. {
                    selected.push(a);
                }
            }
        }
        if selected.is_empty() {
            return Ok(None);
        }
        if selected.len() == 1 {
            return selected[0].fold(g, key, t, fp16);
        }

        // Concatenate ranks and put the independently normalized scales in
        // each up matrix. One FP32 accumulation and one BF16 rounding.
        let (n, k) = (t.shape()[0], t.shape()[1]);
        let mut parts = Vec::new();
        let mut down_all = Vec::new();
        let mut rank = 0usize;
        for a in selected {
            let stem = &a.targets[key];
            let st = SafeTensors::deserialize(&a.map)?;
            let down = st.tensor(&format!("{stem}.lora_down.weight"))?;
            let up = st.tensor(&format!("{stem}.lora_up.weight"))?;
            let r = down.shape()[0];
            let alpha = st
                .tensor(&format!("{stem}.alpha"))
                .ok()
                .map(|x| scalar(&x))
                .transpose()?
                .unwrap_or(r as f32);
            let factor = a.scale * alpha / r as f32;
            ensure!(factor.is_finite(), "nonfinite LoRA factor");
            if factor == 0. {
                continue;
            }
            rank += r;
            down_all.extend(float_data(&down)?);
            let mut up = float_data(&up)?;
            for v in &mut up {
                *v *= factor;
            }
            ensure!(
                up.iter().all(|v| v.is_finite()),
                "nonfinite scaled LoRA weight"
            );
            parts.push((r, up));
        }
        if rank == 0 {
            return Ok(None);
        }
        ensure!(rank <= u32::MAX as usize, "LoRA rank overflow");
        let mut up_all = Vec::with_capacity(n * rank);
        for row in 0..n {
            for (r, up) in &parts {
                up_all.extend_from_slice(&up[row * r..(row + 1) * r]);
            }
        }
        let a = g.data(bytes(&down_all));
        let b = g.data(bytes(&up_all));
        let out = g.data(t.data());
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "lora_fold",
            &[&out, &a, &b],
            &[&[
                n as u32,
                k as u32,
                rank as u32,
                1f32.to_bits(),
                u32::from(fp16),
            ]],
            size(k.div_ceil(16), n.div_ceil(16)),
            256,
            true,
        );
        g.finish(c)?;
        Ok(Some(out))
    }
}
pub struct Adapter {
    map: Mmap,
    targets: HashMap<String, String>,
    visited: std::cell::RefCell<std::collections::HashSet<String>>,
    scale: f32,
    name: String,
}
fn scalar(t: &TensorView) -> Result<f32> {
    ensure!(
        t.shape().iter().product::<usize>() == 1,
        "alpha must be scalar"
    );
    Ok(match t.dtype() {
        Dtype::BF16 => bf16::from_bits(u16::from_le_bytes(t.data().try_into()?)).to_f32(),
        Dtype::F16 => f16::from_bits(u16::from_le_bytes(t.data().try_into()?)).to_f32(),
        Dtype::F32 => f32::from_le_bytes(t.data().try_into()?),
        _ => bail!("unsupported alpha dtype"),
    })
}
fn float_data(t: &TensorView) -> Result<Vec<f32>> {
    let data = t.data();
    let out: Vec<f32> = match t.dtype() {
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F16 => data
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        _ => bail!("unsupported LoRA dtype"),
    };
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite LoRA weight");
    Ok(out)
}
impl Adapter {
    pub fn load(path: &Path, scale: f32, base: &SafeTensors) -> Result<Self> {
        ensure!(
            scale.is_finite() && scale.abs() <= 4.0,
            "LoRA scale must be finite and within -4..4"
        );
        let map = unsafe { Mmap::map(&fs::File::open(path)?)? };
        let st = SafeTensors::deserialize(&map)?;
        let mut allowed = HashMap::new();
        for (key, t) in base.tensors() {
            if let Some(k) = key
                .strip_prefix("model.diffusion_model.")
                .or_else(|| key.strip_prefix("net."))
            {
                if k.starts_with("blocks.") && k.ends_with(".weight") && t.shape().len() == 2 {
                    let k = k.strip_suffix(".weight").unwrap();
                    allowed.insert(format!("lora_unet_{}", k.replace('.', "_")), key.clone());
                    allowed.insert(k.to_string(), key);
                }
            }
        }
        let mut targets = HashMap::new();
        let mut stems = std::collections::HashSet::new();
        for name in st.names() {
            let stem = [".lora_down.weight", ".lora_up.weight", ".alpha"]
                .iter()
                .find_map(|s| name.strip_suffix(s))
                .with_context(|| format!("unsupported LoRA tensor {name}"))?;
            stems.insert(stem.to_string());
        }
        ensure!(!stems.is_empty(), "empty LoRA");
        for stem in stems {
            let key = allowed
                .get(&stem)
                .with_context(|| format!("unsupported LoRA target {stem}"))?;
            ensure!(
                targets.insert(key.clone(), stem.clone()).is_none(),
                "duplicate LoRA target"
            );
            let w = base.tensor(key)?;
            let down = st.tensor(&format!("{stem}.lora_down.weight"))?;
            let up = st.tensor(&format!("{stem}.lora_up.weight"))?;
            ensure!(
                down.shape().len() == 2 && up.shape().len() == 2,
                "LoRA matrices must be rank 2"
            );
            let rank = down.shape()[0];
            ensure!(
                rank > 0
                    && rank <= 256
                    && down.shape()[1] == w.shape()[1]
                    && up.shape() == [w.shape()[0], rank],
                "LoRA shape mismatch {stem}"
            );
            ensure!(
                matches!(down.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32)
                    && matches!(up.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32),
                "unsupported LoRA dtype"
            );
            if let Ok(a) = st.tensor(&format!("{stem}.alpha")) {
                ensure!(scalar(&a)?.is_finite(), "nonfinite alpha");
            }
        }
        Ok(Self {
            map,
            targets,
            visited: Default::default(),
            scale,
            name: path
                .file_name()
                .context("LoRA filename")?
                .to_string_lossy()
                .into_owned(),
        })
    }
    pub fn report(&self) -> Result<Value> {
        ensure!(
            self.visited.borrow().len() == self.targets.len(),
            "not all LoRA targets were loaded"
        );
        Ok(
            json!({"file":self.name,"scale":self.scale,"targets":self.targets.len(),"visited_targets":self.visited.borrow().len(),"method":"fp32 accumulation, bf16 weight rounding, optional fp16 conversion"}),
        )
    }
    pub fn fold(&self, g: &Gpu, key: &str, t: &TensorView, fp16: bool) -> Result<Option<Buffer>> {
        let Some(stem) = self.targets.get(key) else {
            return Ok(None);
        };
        self.visited.borrow_mut().insert(key.to_string());
        if self.scale == 0.0 {
            return Ok(None);
        }
        let st = SafeTensors::deserialize(&self.map)?;
        let down = st.tensor(&format!("{stem}.lora_down.weight"))?;
        let up = st.tensor(&format!("{stem}.lora_up.weight"))?;
        let rank = down.shape()[0];
        let alpha = match st.tensor(&format!("{stem}.alpha")) {
            Ok(t) => scalar(&t)?,
            Err(_) => rank as f32,
        };
        let factor = self.scale * alpha / rank as f32;
        ensure!(factor.is_finite(), "invalid LoRA factor");
        if factor == 0.0 {
            return Ok(None);
        }
        let a = g.data(bytes(&float_data(&down)?));
        let b = g.data(bytes(&float_data(&up)?));
        let out = g.data(t.data());
        let (n, k) = (t.shape()[0], t.shape()[1]);
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "lora_fold",
            &[&out, &a, &b],
            &[&[
                n as u32,
                k as u32,
                rank as u32,
                factor.to_bits(),
                u32::from(fp16),
            ]],
            size(k.div_ceil(16), n.div_ceil(16)),
            256,
            true,
        );
        g.finish(c)?;
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multiple_adapters_match_cpu() -> Result<()> {
        use safetensors::tensor::serialize_to_file;
        let dir = tempfile::tempdir()?;
        let key = "net.blocks.0.self_attn.q_proj.weight";
        let w = [bf16::from_f32(0.5).to_bits(); 6];
        let base_path = dir.path().join("base.safetensors");
        serialize_to_file(
            [(key, TensorView::new(Dtype::BF16, vec![2, 3], bytes(&w))?)],
            None,
            &base_path,
        )?;
        let base = fs::read(base_path)?;
        let st = SafeTensors::deserialize(&base)?;
        let mut specs = vec![];
        for (idx, (d, u, scale)) in [(0.5f32, 0.25f32, 0.75f32), (0.25, 0.5, -0.25)]
            .into_iter()
            .enumerate()
        {
            let path = dir.path().join(format!("{idx}.safetensors"));
            serialize_to_file(
                [
                    (
                        "blocks.0.self_attn.q_proj.lora_down.weight",
                        TensorView::new(Dtype::F32, vec![1, 3], bytes(&[d; 3]))?,
                    ),
                    (
                        "blocks.0.self_attn.q_proj.lora_up.weight",
                        TensorView::new(Dtype::F32, vec![2, 1], bytes(&[u; 2]))?,
                    ),
                ],
                None,
                &path,
            )?;
            specs.push((path.to_str().unwrap().to_owned(), scale));
        }
        let set = AdapterSet::load(&specs, &st)?;
        let g = Gpu::new_for("dit")?;
        for fp16 in [false, true] {
            let b = set.fold(&g, key, &st.tensor(key)?, fp16)?.unwrap();
            let actual = unsafe { std::slice::from_raw_parts(b.contents().cast::<u16>(), 6) };
            let expected = bf16::from_f32(0.5625);
            assert_eq!(
                actual,
                &[if fp16 {
                    f16::from_f32(expected.to_f32()).to_bits()
                } else {
                    expected.to_bits()
                }; 6]
            );
        }
        assert_eq!(set.report()?.as_array().unwrap().len(), 2);
        specs.iter_mut().for_each(|s| s.1 = 0.);
        let zero = AdapterSet::load(&specs, &st)?;
        assert!(zero.fold(&g, key, &st.tensor(key)?, false)?.is_none());
        assert_eq!(zero.report()?.as_array().unwrap().len(), 2);
        Ok(())
    }
    #[test]
    fn metal_fold_matches_cpu() -> Result<()> {
        let g = Gpu::new_for("dit")?;
        let (n, k, rank) = (19usize, 23usize, 17usize);
        let w: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32((i as i32 % 19 - 9) as f32 / 32.).to_bits())
            .collect();
        let a: Vec<f32> = (0..rank * k)
            .map(|i| (i as i32 % 13 - 6) as f32 / 64.)
            .collect();
        let b: Vec<f32> = (0..n * rank)
            .map(|i| (i as i32 % 11 - 5) as f32 / 32.)
            .collect();
        let (a_buf, b_buf) = (g.data(bytes(&a)), g.data(bytes(&b)));
        for scale in [-0.5f32, 0.0, 1.25] {
            for fp16 in [false, true] {
                let out = g.data(bytes(&w));
                let c = g.q.new_command_buffer();
                g.dispatch(
                    c,
                    "lora_fold",
                    &[&out, &a_buf, &b_buf],
                    &[&[
                        n as u32,
                        k as u32,
                        rank as u32,
                        scale.to_bits(),
                        u32::from(fp16),
                    ]],
                    size(k.div_ceil(16), n.div_ceil(16)),
                    256,
                    true,
                );
                g.finish(c)?;
                let result =
                    unsafe { std::slice::from_raw_parts(out.contents().cast::<u16>(), n * k) };
                for i in 0..n * k {
                    let mut sum = 0.0f32;
                    for j in 0..rank {
                        sum = b[i / k * rank + j].mul_add(a[j * k + i % k], sum);
                    }
                    let z = bf16::from_f32(bf16::from_bits(w[i]).to_f32() + scale * sum);
                    let expected = if fp16 {
                        f16::from_f32(z.to_f32()).to_bits()
                    } else {
                        z.to_bits()
                    };
                    assert_eq!(result[i], expected, "scale {scale}, fp16 {fp16}, index {i}");
                }
            }
        }
        Ok(())
    }
}

pub fn bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 2, "usage: lora-bench DIT LORA");
    let g = Gpu::new_for("all")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let base = SafeTensors::deserialize(&map)?;
    let adapter = Adapter::load(Path::new(&args[1]), 1., &base)?;
    let st = SafeTensors::deserialize(&adapter.map)?;
    let mut rows = Vec::new();
    for suffix in [
        "blocks.0.self_attn.q_proj.weight",
        "blocks.0.mlp.layer1.weight",
        "blocks.0.mlp.layer2.weight",
    ] {
        let key = adapter
            .targets
            .keys()
            .find(|k| k.ends_with(suffix))
            .context("benchmark target missing")?;
        let stem = &adapter.targets[key];
        let w = base.tensor(key)?;
        let down = st.tensor(&format!("{stem}.lora_down.weight"))?;
        let up = st.tensor(&format!("{stem}.lora_up.weight"))?;
        let rank = down.shape()[0];
        let (n, k) = (w.shape()[0], w.shape()[1]);
        let factor = st
            .tensor(&format!("{stem}.alpha"))
            .ok()
            .map(|a| scalar(&a))
            .transpose()?
            .unwrap_or(rank as f32)
            / rank as f32;
        let (a, b) = (
            g.data(bytes(&float_data(&down)?)),
            g.data(bytes(&float_data(&up)?)),
        );
        let out = [
            g.alloc(w.data().len()),
            g.alloc(w.data().len()),
            g.alloc(w.data().len()),
        ];
        let mut gpu = [vec![], vec![], vec![]];
        for round in 0..4 {
            for off in 0..3 {
                let i = (round + off) % 3;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        w.data().as_ptr(),
                        out[i].contents().cast::<u8>(),
                        w.data().len(),
                    )
                };
                g.reset_metrics();
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    let tile = if i == 0 { 16 } else { 32 };
                    g.dispatch(
                        c,
                        ["lora_fold", "lora_fold_simd", "lora_fold_simd_half"][i],
                        &[&out[i], &a, &b],
                        &[&[n as u32, k as u32, rank as u32, factor.to_bits(), 1]],
                        size(k.div_ceil(tile), n.div_ceil(tile)),
                        if i == 0 { 256 } else { 128 },
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
                if round > 0 {
                    gpu[i].push(g.gpu_ms.get());
                }
            }
        }
        let read = |i: usize| unsafe {
            std::slice::from_raw_parts(out[i].contents().cast::<u16>(), n * k)
        };
        let error = |i| {
            let mut diff = 0;
            let mut max = 0f32;
            let mut sum = 0f64;
            for (&x, &y) in read(0).iter().zip(read(i)) {
                if x != y {
                    diff += 1;
                }
                let d = (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs();
                max = max.max(d);
                sum += d as f64;
            }
            json!({"different_weights":diff,"max_abs":max,"mean_abs":sum/(n*k) as f64})
        };
        let f32_error = error(1);
        let f16_error = error(2);
        for t in &mut gpu {
            t.sort_by(f64::total_cmp);
        }
        let row = json!({"target":suffix,"shape":[n,k],"rank":rank,"scalar_ms":gpu[0],"simd_ms":gpu[1],"scalar_median_ms":gpu[0][1],"simd_median_ms":gpu[1][1],"fp32_error":f32_error,"fp16_error":f16_error,"half_median_ms":gpu[2][1],"half_ms":gpu[2],"total_weights":n*k});
        eprintln!("{row}");
        rows.push(row);
    }
    println!("{}", json!({"runs":rows}));
    Ok(())
}

/// Explicit reusable BF16 checkpoint, not an implicit cache. Preserve all
/// untouched tensors and their offsets, and publish only after all folds pass.
pub fn bake(args: &[String]) -> Result<()> {
    use std::io::Write;
    ensure!(
        args.len() == 4,
        "usage: bake-lora BASE LORA SCALE OUTPUT.safetensors"
    );
    let start = Instant::now();
    let dst = Path::new(&args[3]);
    ensure!(!dst.exists(), "output already exists");
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let source = fs::File::open(&args[0])?;
    let map = unsafe { Mmap::map(&source)? };
    let st = SafeTensors::deserialize(&map)?;
    let scale: f32 = args[2].parse()?;
    let adapter = Adapter::load(Path::new(&args[1]), scale, &st)?;
    let g = Gpu::new_for("dit")?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    // Walk the original file in offset order. Never write base data that
    // will be replaced by a folded tensor. Preserve the header and gaps.
    let mut keys = Vec::new();
    for key in adapter.targets.keys() {
        let t = st.tensor(key)?;
        keys.push((t.data().as_ptr() as usize - map.as_ptr() as usize, key));
    }
    keys.sort_unstable_by_key(|x| x.0);
    let mut cursor = 0usize;
    let mut copy_seconds = 0.0;
    let mut fold_seconds = 0.0;
    let mut changed_bytes = 0usize;
    for (offset, key) in keys {
        let t = st.tensor(key)?;
        ensure!(t.dtype() == Dtype::BF16, "bake requires BF16 target {key}");
        ensure!(
            offset >= cursor && offset + t.data().len() <= map.len(),
            "invalid tensor offset"
        );
        let t0 = Instant::now();
        tmp.as_file_mut().write_all(&map[cursor..offset])?;
        copy_seconds += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        objc::rc::autoreleasepool(|| -> Result<()> {
            if let Some(b) = adapter.fold(&g, key, &t, false)? {
                let raw = unsafe {
                    std::slice::from_raw_parts(b.contents().cast::<u8>(), t.data().len())
                };
                ensure!(
                    raw.chunks_exact(2)
                        .all(|p| bf16::from_bits(u16::from_le_bytes([p[0], p[1]])).is_finite()),
                    "nonfinite folded weight {key}"
                );
                tmp.as_file_mut().write_all(raw)?;
                changed_bytes += raw.len();
            } else {
                tmp.as_file_mut().write_all(t.data())?;
            }
            Ok(())
        })?;
        fold_seconds += t0.elapsed().as_secs_f64();
        cursor = offset + t.data().len();
    }
    let t0 = Instant::now();
    tmp.as_file_mut().write_all(&map[cursor..])?;
    copy_seconds += t0.elapsed().as_secs_f64();
    ensure!(
        tmp.as_file().metadata()?.len() == map.len() as u64,
        "output length mismatch"
    );
    let report = adapter.report()?;
    tmp.as_file().sync_all()?;
    // Check the finished file before atomic no-clobber publication.
    {
        let check = unsafe { Mmap::map(tmp.as_file())? };
        let parsed = SafeTensors::deserialize(&check)?;
        ensure!(
            parsed.names().len() == st.names().len(),
            "tensor count mismatch"
        );
    }
    tmp.persist_noclobber(dst)?;
    println!(
        "{}",
        json!({"backend":"rust-metal","operation":"bake-lora","write_strategy":"single-pass-offset-order","base":Path::new(&args[0]).file_name().map(|s|s.to_string_lossy()),"output":dst.file_name().map(|s|s.to_string_lossy()),"adapter":report,"file_bytes":map.len(),"folded_bytes":changed_bytes,"copy_seconds":copy_seconds,"fold_seconds":fold_seconds,"total_seconds":start.elapsed().as_secs_f64(),"memory":memory_report()})
    );
    Ok(())
}

#[cfg(test)]
mod bake_tests {
    use super::*;
    #[test]
    fn bake_preserves_source_and_unrelated_tensors() -> Result<()> {
        use safetensors::tensor::serialize_to_file;
        let dir = tempfile::tempdir()?;
        let base = dir.path().join("base.safetensors");
        let lora = dir.path().join("lora.safetensors");
        let out = dir.path().join("out.safetensors");
        let w = vec![bf16::from_f32(0.5).to_bits(); 6];
        let untouched = vec![bf16::from_f32(-0.25).to_bits(); 3];
        let down = vec![bf16::from_f32(0.5).to_bits(); 3];
        let up = vec![bf16::from_f32(0.25).to_bits(); 2];
        let key = "model.diffusion_model.blocks.0.self_attn.q_proj.weight";
        serialize_to_file(
            [
                (key, TensorView::new(Dtype::BF16, vec![2, 3], bytes(&w))?),
                (
                    "other",
                    TensorView::new(Dtype::BF16, vec![3], bytes(&untouched))?,
                ),
            ],
            None,
            &base,
        )?;
        serialize_to_file(
            [
                (
                    "blocks.0.self_attn.q_proj.lora_down.weight",
                    TensorView::new(Dtype::BF16, vec![1, 3], bytes(&down))?,
                ),
                (
                    "blocks.0.self_attn.q_proj.lora_up.weight",
                    TensorView::new(Dtype::BF16, vec![2, 1], bytes(&up))?,
                ),
            ],
            None,
            &lora,
        )?;
        let original = fs::read(&base)?;
        let args = vec![
            base.to_string_lossy().into_owned(),
            lora.to_string_lossy().into_owned(),
            "1".into(),
            out.to_string_lossy().into_owned(),
        ];
        bake(&args)?;
        let baked = fs::read(&out)?;
        let st = SafeTensors::deserialize(&baked)?;
        assert_eq!(st.tensor("other")?.data(), bytes(&untouched));
        assert_eq!(
            st.tensor(key)?.data(),
            bytes(&vec![bf16::from_f32(0.625).to_bits(); 6])
        );
        assert_eq!(fs::read(&base)?, original);
        assert!(bake(&args).is_err());
        assert_eq!(fs::read(&out)?, baked);
        let zero = dir.path().join("zero.safetensors");
        let mut zero_args = args;
        zero_args[2] = "0".into();
        zero_args[3] = zero.to_string_lossy().into_owned();
        bake(&zero_args)?;
        assert_eq!(fs::read(zero)?, original);
        Ok(())
    }
}
