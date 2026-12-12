// Native load-time LoRA folding. Only conventional DiT block adapters.
use super::*;
use safetensors::tensor::TensorView;
mod plan;
use plan::{checkpoint_aliases, plan_targets, Target};
#[derive(Clone, Copy)]
pub(crate) enum Scope {
    All,
    Text,
    DiT,
}
impl Scope {
    fn contains(self, key: &str) -> bool {
        let text = key.contains(".llm_adapter.");
        match self {
            Self::All => true,
            Self::Text => text,
            Self::DiT => !text,
        }
    }
}
pub(crate) fn specs(env: &Environment) -> Result<Vec<(String, f32)>> {
    if let Ok(raw) = env.var("ANIMA_LORAS") {
        Ok(serde_json::from_str(&raw)?)
    } else if let Ok(path) = env.var("ANIMA_LORA") {
        Ok(vec![(
            path,
            env.var("ANIMA_LORA_SCALE")
                .unwrap_or_else(|_| "1".into())
                .parse()?,
        )])
    } else {
        Ok(Vec::new())
    }
}
pub(crate) struct AdapterSet(Vec<Adapter>);
impl AdapterSet {
    pub fn load(specs: &[(String, f32)], base: &SafeTensors) -> Result<Self> {
        let allowed = if specs.is_empty() {
            HashMap::new()
        } else {
            checkpoint_aliases(base)?
        };
        Ok(Self(
            specs
                .iter()
                .map(|(p, s)| Adapter::load_with_aliases(Path::new(p), *s, base, &allowed))
                .collect::<Result<_>>()?,
        ))
    }
    #[cfg(test)]
    pub fn report(&self) -> Result<Value> {
        self.report_for(Scope::All)
    }
    pub(crate) fn report_for(&self, scope: Scope) -> Result<Value> {
        Ok(json!(self
            .0
            .iter()
            .map(|a| a.report_for(scope))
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
        let mut rank = 0usize;
        for adapter in selected {
            let target = &adapter.targets[key];
            let down = target.down.view(&adapter.map)?;
            let up = target.up.view(&adapter.map)?;
            let r = down.shape()[0];
            if target.factor == 0. {
                continue;
            }
            let offset = rank;
            rank = rank.checked_add(r).context("LoRA rank overflow")?;
            parts.push((offset, r, target.factor, down, up));
        }
        if rank == 0 {
            return Ok(None);
        }
        ensure!(rank <= u32::MAX as usize, "LoRA rank overflow");
        let (a, b) = (g.alloc(rank * k * 4), g.alloc(n * rank * 4));
        {
            // CPU owns fresh shared buffers until dispatch; no GPU consumer
            // or other writer exists. All elements are filled exactly once.
            let dst_a =
                unsafe { std::slice::from_raw_parts_mut(a.contents().cast::<f32>(), rank * k) };
            let dst_b =
                unsafe { std::slice::from_raw_parts_mut(b.contents().cast::<f32>(), n * rank) };
            for (offset, r, factor, down, up) in parts {
                write_factors(
                    &down,
                    &mut dst_a[offset * k..(offset + r) * k],
                    0,
                    k * r,
                    1.,
                )?;
                for row in 0..n {
                    write_factors(
                        &up,
                        &mut dst_b[row * rank + offset..row * rank + offset + r],
                        row * r,
                        r,
                        factor,
                    )?;
                }
            }
        }
        let out = g.data(t.data());
        dispatch_fold(g, "lora_fold", &out, &a, &b, n, k, rank, 1., fp16)?;
        Ok(Some(out))
    }
}
pub struct Adapter {
    map: Mmap,
    targets: HashMap<String, Target>,
    visited: std::cell::RefCell<std::collections::HashSet<String>>,
    scale: f32,
    name: String,
}
fn write_factors(
    t: &TensorView,
    out: &mut [f32],
    start: usize,
    count: usize,
    scale: f32,
) -> Result<()> {
    ensure!(out.len() == count, "invalid factor output");
    let end = start.checked_add(count).context("factor span overflow")?;
    match t.dtype() {
        Dtype::BF16 | Dtype::F16 => {
            let data = t
                .data()
                .get(start * 2..end * 2)
                .context("invalid factor span")?;
            for (dst, b) in out.iter_mut().zip(data.chunks_exact(2)) {
                let bits = u16::from_le_bytes([b[0], b[1]]);
                let value = if t.dtype() == Dtype::BF16 {
                    bf16::from_bits(bits).to_f32()
                } else {
                    f16::from_bits(bits).to_f32()
                };
                *dst = value * scale;
            }
        }
        Dtype::F32 => {
            let data = t
                .data()
                .get(start * 4..end * 4)
                .context("invalid factor span")?;
            for (dst, b) in out.iter_mut().zip(data.chunks_exact(4)) {
                *dst = f32::from_le_bytes(b.try_into().unwrap()) * scale;
            }
        }
        _ => bail!("unsupported LoRA dtype"),
    }
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite LoRA weight");
    Ok(())
}
fn factor_buffer(g: &Gpu, t: &TensorView) -> Result<Buffer> {
    let n = t.shape().iter().product();
    let b = g.alloc(n * 4);
    let out = unsafe { std::slice::from_raw_parts_mut(b.contents().cast::<f32>(), n) };
    write_factors(t, out, 0, n, 1.)?;
    Ok(b)
}
impl Adapter {
    pub fn load(path: &Path, scale: f32, base: &SafeTensors) -> Result<Self> {
        Self::load_with_aliases(path, scale, base, &checkpoint_aliases(base)?)
    }
    fn load_with_aliases(
        path: &Path,
        scale: f32,
        base: &SafeTensors,
        allowed: &HashMap<String, String>,
    ) -> Result<Self> {
        ensure!(
            scale.is_finite() && scale.abs() <= 4.0,
            "LoRA scale must be finite and within -4..4"
        );
        let map = unsafe { Mmap::map(&fs::File::open(path)?)? };
        let st = SafeTensors::deserialize(&map)?;
        let targets = plan_targets(base, &st, &map, allowed, scale)?;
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
        self.report_for(Scope::All)
    }
    fn report_for(&self, scope: Scope) -> Result<Value> {
        let targets = self.targets.keys().filter(|k| scope.contains(k)).count();
        let visited = self
            .visited
            .borrow()
            .iter()
            .filter(|k| scope.contains(k))
            .count();
        ensure!(
            visited == targets,
            "not all LoRA targets were loaded: {visited}/{targets}"
        );
        Ok(
            json!({"file":self.name,"scale":self.scale,"targets":targets,"visited_targets":visited,"total_targets":self.targets.len(),"method":"fp32 accumulation, bf16 weight rounding, optional fp16 conversion"}),
        )
    }
    pub fn fold(&self, g: &Gpu, key: &str, t: &TensorView, fp16: bool) -> Result<Option<Buffer>> {
        let Some(target) = self.targets.get(key) else {
            return Ok(None);
        };
        self.visited.borrow_mut().insert(key.to_string());
        if self.scale == 0.0 {
            return Ok(None);
        }
        let down = target.down.view(&self.map)?;
        let up = target.up.view(&self.map)?;
        let rank = down.shape()[0];
        let factor = target.factor;
        if factor == 0.0 {
            return Ok(None);
        }
        let a = factor_buffer(g, &down)?;
        let b = factor_buffer(g, &up)?;
        let out = g.data(t.data());
        let (n, k) = (t.shape()[0], t.shape()[1]);
        dispatch_fold(g, "lora_fold", &out, &a, &b, n, k, rank, factor, fp16)?;
        Ok(Some(out))
    }
}

// Single and stacked adapters share one checked dispatch. Preserve the
// exact BF16 rounding before optional FP16 conversion.
#[allow(clippy::too_many_arguments)]
fn dispatch_fold(
    g: &Gpu,
    kernel: &str,
    out: &Buffer,
    a: &Buffer,
    b: &Buffer,
    n: usize,
    k: usize,
    rank: usize,
    scale: f32,
    fp16: bool,
) -> Result<()> {
    let bad = g.data(&0u32.to_le_bytes());
    let c = g.q.new_command_buffer();
    let tile = if kernel == "lora_fold" { 16 } else { 32 };
    g.dispatch(
        c,
        kernel,
        &[out, a, b, &bad],
        &[&[
            n as u32,
            k as u32,
            rank as u32,
            scale.to_bits(),
            u32::from(fp16),
        ]],
        size(k.div_ceil(tile), n.div_ceil(tile)),
        if tile == 16 { 256 } else { 128 },
        true,
    );
    g.finish(c)?;
    ensure!(
        unsafe { *bad.contents().cast::<u32>() } == 0,
        "nonfinite folded LoRA weight"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn factor_pack_mixed_types_and_slices() -> Result<()> {
        let values = [-0.0f32, 0.125, -1.25, 2.];
        let f16s = values.map(|v| f16::from_f32(v).to_bits());
        let bf16s = values.map(|v| bf16::from_f32(v).to_bits());
        for (dtype, raw) in [
            (Dtype::F32, bytes(&values)),
            (Dtype::F16, bytes(&f16s)),
            (Dtype::BF16, bytes(&bf16s)),
        ] {
            let t = TensorView::new(dtype, vec![2, 2], raw)?;
            let mut out = [0.; 4];
            write_factors(&t, &mut out, 0, 4, -0.25)?;
            assert_eq!(out.map(f32::to_bits), values.map(|v| (v * -0.25).to_bits()));
            write_factors(&t, &mut out[..2], 2, 2, 1.)?;
            assert_eq!(out[..2], values[2..]);
            assert!(write_factors(&t, &mut out[..2], 3, 2, 1.).is_err());
        }
        let bad = [f32::INFINITY];
        assert!(write_factors(
            &TensorView::new(Dtype::F32, vec![1], bytes(&bad))?,
            &mut [0.],
            0,
            1,
            1.
        )
        .is_err());
        Ok(())
    }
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
    fn checked_fold_rejects_overflow_and_nonfinite() -> Result<()> {
        let g = Gpu::new_for("all")?;
        let a = g.data(bytes(&[512f32; 3 * 7]));
        let b = g.data(bytes(&[512f32; 5 * 3]));
        for kernel in ["lora_fold", "lora_fold_simd", "lora_fold_simd_half"] {
            let out = g.data(bytes(&[0u16; 35]));
            assert!(dispatch_fold(&g, kernel, &out, &a, &b, 5, 7, 3, 1., true).is_err());
            let out = g.data(bytes(&[0x7fc0u16; 35]));
            assert!(dispatch_fold(&g, kernel, &out, &a, &b, 5, 7, 3, 0.001, false).is_err());
            let out = g.data(bytes(&[0u16; 35]));
            dispatch_fold(&g, kernel, &out, &a, &b, 5, 7, 3, 0.001, false)?;
            let out = g.data(bytes(&[0u16; 35]));
            assert!(dispatch_fold(&g, kernel, &out, &a, &b, 5, 7, 3, f32::MAX, false).is_err());
        }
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
                dispatch_fold(
                    &g,
                    "lora_fold",
                    &out,
                    &a_buf,
                    &b_buf,
                    n,
                    k,
                    rank,
                    scale,
                    fp16,
                )?;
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

pub fn inspect(args: &[String]) -> Result<()> {
    ensure!(args.len() == 3, "usage: inspect-lora DIT LORA SCALE");
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let base = SafeTensors::deserialize(&map)?;
    let adapter = Adapter::load(Path::new(&args[1]), args[2].parse()?, &base)?;
    println!(
        "{}",
        json!({"file":adapter.name,"scale":adapter.scale,"targets":adapter.targets.len(),"text_targets":adapter.targets.keys().filter(|k|Scope::Text.contains(k)).count(),"dit_targets":adapter.targets.keys().filter(|k|Scope::DiT.contains(k)).count(),"validation":"tensor_mapping_shapes_dtypes_alpha_only"})
    );
    Ok(())
}

pub fn bench(args: &[String]) -> Result<()> {
    ensure!(args.len() == 2, "usage: lora-bench DIT LORA");
    let g = Gpu::new_for("all")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let base = SafeTensors::deserialize(&map)?;
    let adapter = Adapter::load(Path::new(&args[1]), 1., &base)?;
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
        let target = &adapter.targets[key];
        let w = base.tensor(key)?;
        let down = target.down.view(&adapter.map)?;
        let up = target.up.view(&adapter.map)?;
        let rank = down.shape()[0];
        let (n, k) = (w.shape()[0], w.shape()[1]);
        let factor = target.factor;
        let (a, b) = (factor_buffer(&g, &down)?, factor_buffer(&g, &up)?);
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
                    dispatch_fold(
                        &g,
                        ["lora_fold", "lora_fold_simd", "lora_fold_simd_half"][i],
                        &out[i],
                        &a,
                        &b,
                        n,
                        k,
                        rank,
                        factor,
                        true,
                    )?;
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
