use super::*;
struct Image {
    b: Buffer,
    h: usize,
    w: usize,
    c: usize,
}
impl Image {
    fn count(&self) -> usize {
        self.h * self.w * self.c
    }
}
struct Decoder<'a> {
    g: &'a Gpu,
    st: SafeTensors<'a>,
    peak: u64,
    trace: Vec<Value>,
    // Only populated during a multi-image stage; cleared at its boundary.
    stage_weights: std::cell::RefCell<Option<HashMap<String, Buffer>>>,
    stage_convs:
        std::cell::RefCell<Option<HashMap<(String, usize), (usize, usize, Buffer, Buffer)>>>,
    weight_loads: std::cell::Cell<usize>,
    weight_hits: std::cell::Cell<usize>,
}
impl<'a> Decoder<'a> {
    fn weight(&self, key: &str, n: usize) -> Result<Buffer> {
        if let Some(b) = self
            .stage_weights
            .borrow()
            .as_ref()
            .and_then(|m| m.get(key))
        {
            ensure!(b.length() == (n * 2) as u64, "invalid cached {key}");
            self.weight_hits.set(self.weight_hits.get() + 1);
            return Ok(b.clone());
        }
        let t = self.st.tensor(key).with_context(|| key.to_owned())?;
        ensure!(
            t.dtype() == Dtype::BF16 && t.data().len() == n * 2,
            "invalid {key}"
        );
        let b = self.g.fp16_from_bf16(t.data());
        self.weight_loads.set(self.weight_loads.get() + 1);
        if let Some(m) = self.stage_weights.borrow_mut().as_mut() {
            m.insert(key.to_owned(), b.clone());
        }
        Ok(b)
    }
    fn observe(&mut self) {
        self.peak = self.peak.max(self.g.d.current_allocated_size());
    }
    fn conv(&mut self, x: &Image, key: &str, up: usize) -> Result<Image> {
        self.conv_inner(x, key, up, None)
    }
    fn conv_inner(
        &mut self,
        x: &Image,
        key: &str,
        up: usize,
        residual: Option<&Image>,
    ) -> Result<Image> {
        if self.g.vae_reuse {
            objc::rc::autoreleasepool(|| self.conv_impl(x, key, up, residual))
        } else {
            self.conv_impl(x, key, up, residual)
        }
    }
    fn conv_weights(&self, channels: usize, key: &str) -> Result<(usize, usize, Buffer, Buffer)> {
        let identity = (key.to_owned(), channels);
        if let Some(v) = self
            .stage_convs
            .borrow()
            .as_ref()
            .and_then(|m| m.get(&identity))
        {
            self.weight_hits.set(self.weight_hits.get() + 1);
            return Ok(v.clone());
        }
        let t = self
            .st
            .tensor(&format!("{key}.weight"))
            .with_context(|| key.to_owned())?;
        let dims = t.shape();
        ensure!(
            t.dtype() == Dtype::BF16 && (dims.len() == 4 || dims.len() == 5),
            "invalid conv {key}"
        );
        let co = dims[0];
        let ci = dims[1];
        let k = dims[dims.len() - 1];
        let time = if dims.len() == 5 { dims[2] } else { 1 };
        ensure!(
            ci == channels && ci % 4 == 0 && dims[dims.len() - 2] == k && (k == 1 || k == 3),
            "conv shape {key}"
        );
        let raw = t.data();
        let w = self.g.alloc(co * ci * k * k * 2);
        let dst =
            unsafe { std::slice::from_raw_parts_mut(w.contents().cast::<u16>(), co * ci * k * k) };
        let mut j = 0;
        for o in 0..co {
            for y in 0..k {
                for z in 0..k {
                    for i in 0..ci {
                        let ix = ((((o * ci + i) * time + time - 1) * k + y) * k + z) * 2;
                        dst[j] = f16::from_f32(
                            bf16::from_bits(u16::from_le_bytes([raw[ix], raw[ix + 1]])).to_f32(),
                        )
                        .to_bits();
                        j += 1;
                    }
                }
            }
        }
        let b = self.weight(&format!("{key}.bias"), co)?;
        self.weight_loads.set(self.weight_loads.get() + 1);
        let prepared = (co, k, w, b);
        if let Some(m) = self.stage_convs.borrow_mut().as_mut() {
            m.insert(identity, prepared.clone());
        }
        Ok(prepared)
    }
    fn norm_conv_striped(
        &mut self,
        x: &Image,
        norm_key: &str,
        conv_key: &str,
        rows: usize,
    ) -> Result<Image> {
        objc::rc::autoreleasepool(|| {
            let (co, k, w, b) = self.conv_weights(x.c, conv_key)?;
            ensure!(
                k == 3 && x.c % 8 == 0,
                "striped convolution needs 3x3 and aligned input"
            );
            let g = self.g;
            let norm = self.weight(norm_key, x.c)?;
            let out = Image {
                b: g.alloc(x.h * x.w * co * 2),
                h: x.h,
                w: x.w,
                c: co,
            };
            let band = g.alloc((rows + 2).min(x.h) * x.w * x.c * 2);
            for start in (0..x.h).step_by(rows) {
                let end = (start + rows).min(x.h);
                let first = start.saturating_sub(1);
                let last = (end + 1).min(x.h);
                let count = last - first;
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let cmd = g.q.new_command_buffer();
                    g.dispatch_offsets(
                        cmd,
                        "vae_norm",
                        &[&x.b, &norm, &band],
                        &[first * x.w * x.c * 2, 0, 0],
                        &[&[(count * x.w) as u32, x.c as u32], &[1]],
                        size(count * x.w, 1),
                        32,
                        true,
                    );
                    g.dispatch_offsets(
                        cmd,
                        "vae_conv_stripe",
                        &[&band, &w, &b, &out.b],
                        &[0, 0, 0, start * x.w * co * 2],
                        &[
                            &[count as u32, x.w as u32, x.c as u32, co as u32, 3, 1],
                            &[(start - first) as u32, (end - start) as u32],
                        ],
                        size(co.div_ceil(64), ((end - start) * x.w).div_ceil(64)),
                        128,
                        true,
                    );
                    self.observe();
                    g.finish(cmd)?;
                    Ok(())
                })?;
            }
            Ok(out)
        })
    }
    fn conv_impl(
        &mut self,
        x: &Image,
        key: &str,
        up: usize,
        residual: Option<&Image>,
    ) -> Result<Image> {
        let (co, k, w, b) = self.conv_weights(x.c, key)?;
        let ci = x.c;
        let h = x.h * up;
        let width = x.w * up;
        let out = Image {
            b: if self.g.vae_reuse && residual.is_some() {
                residual.unwrap().b.clone()
            } else {
                self.g.alloc(h * width * co * 2)
            },
            h,
            w: width,
            c: co,
        };
        let g = self.g;
        let cmd = g.q.new_command_buffer();
        let mut buffers = vec![&x.b, &w, &b, &out.b];
        let kernel = if let Some(r) = residual {
            ensure!(
                r.h == h && r.w == width && r.c == co && ci % 8 == 0,
                "fused VAE shape"
            );
            buffers.push(&r.b);
            "vae_conv_residual"
        } else if g.fast_vae && ci % 8 == 0 {
            "vae_conv_wide"
        } else {
            "vae_conv"
        };
        g.dispatch(
            cmd,
            kernel,
            &buffers,
            &[&[
                x.h as u32, x.w as u32, ci as u32, co as u32, k as u32, up as u32,
            ]],
            size(co.div_ceil(64), (h * width).div_ceil(64)),
            128,
            true,
        );
        self.observe();
        g.finish(cmd)?;
        Ok(out)
    }
    fn norm(&mut self, x: &Image, key: &str, silu: bool) -> Result<Image> {
        self.norm_inner(x, key, silu, false)
    }
    fn norm_inner(&mut self, x: &Image, key: &str, silu: bool, exclusive: bool) -> Result<Image> {
        if self.g.vae_reuse {
            objc::rc::autoreleasepool(|| self.norm_impl(x, key, silu, exclusive))
        } else {
            self.norm_impl(x, key, silu, exclusive)
        }
    }
    fn norm_impl(&mut self, x: &Image, key: &str, silu: bool, exclusive: bool) -> Result<Image> {
        let w = self.weight(key, x.c)?;
        let out = Image {
            b: if exclusive && self.g.vae_reuse {
                x.b.clone()
            } else {
                self.g.alloc(x.count() * 2)
            },
            h: x.h,
            w: x.w,
            c: x.c,
        };
        let g = self.g;
        let cmd = g.q.new_command_buffer();
        g.dispatch(
            cmd,
            "vae_norm",
            &[&x.b, &w, &out.b],
            &[&[(x.h * x.w) as u32, x.c as u32], &[u32::from(silu)]],
            size(x.h * x.w, 1),
            32,
            true,
        );
        self.observe();
        g.finish(cmd)?;
        Ok(out)
    }
    fn add(&mut self, x: &Image, y: &Image) -> Result<()> {
        ensure!(
            x.count() == y.count() && x.h == y.h && x.w == y.w && x.c == y.c,
            "residual shape mismatch"
        );
        let g = self.g;
        let cmd = g.q.new_command_buffer();
        g.dispatch(
            cmd,
            "vae_add",
            &[&x.b, &y.b],
            &[&[x.count() as u32]],
            size(x.count(), 1),
            256,
            false,
        );
        self.observe();
        g.finish(cmd)?;
        Ok(())
    }
    fn residual(&mut self, x: Image, key: &str) -> Result<Image> {
        let rows = std::env::var("ANIMA_VAE_STRIP_ROWS")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        ensure!(
            rows == 0 || (self.g.vae_reuse && rows >= 32 && rows <= 1024 && rows % 32 == 0),
            "invalid VAE stripes or missing reuse"
        );
        let b = if rows > 0 && x.h > rows && x.c % 8 == 0 {
            self.norm_conv_striped(
                &x,
                &format!("{key}.residual.0.gamma"),
                &format!("{key}.residual.2"),
                rows,
            )?
        } else {
            let a = self.norm(&x, &format!("{key}.residual.0.gamma"), true)?;
            self.conv(&a, &format!("{key}.residual.2"), 1)?
        };
        let a = self.norm_inner(&b, &format!("{key}.residual.3.gamma"), true, true)?;
        drop(b);
        let fuse = self.g.fast_vae && x.c == a.c && a.c % 8 == 0;
        // Last residual convolution has the same output width as its input.
        let out = self.conv_inner(&a, &format!("{key}.residual.6"), 1, fuse.then_some(&x))?;
        drop(a);
        if fuse {
            return Ok(out);
        }
        if x.c == out.c {
            self.add(&out, &x)?
        } else {
            let y = self.conv(&x, &format!("{key}.shortcut"), 1)?;
            self.add(&out, &y)?
        }
        Ok(out)
    }
    fn attn(&mut self, x: Image) -> Result<Image> {
        let key = "decoder.middle.1";
        ensure!(x.c == 384, "vae attention width");
        let a = self.norm(&x, &format!("{key}.norm.gamma"), false)?;
        let b = self.conv(&a, &format!("{key}.to_qkv"), 1)?;
        drop(a);
        let m = x.h * x.w;
        let g = self.g;
        ensure!(
            if g.vae_packed_kv {
                matches!(g.vae_queries, 24 | 32 | 48)
            } else {
                matches!(g.vae_queries, 16 | 32 | 64)
            },
            "packed VAE requires 24/32/48 queries; unpacked requires 16/32/64"
        );
        let out = Image {
            b: g.alloc(m * 384 * 2),
            h: x.h,
            w: x.w,
            c: 384,
        };
        let pool_factor = std::env::var("ANIMA_VAE_POOL_KV")
            .unwrap_or_else(|_| "1".into())
            .parse::<usize>()?;
        ensure!(
            matches!(pool_factor, 1 | 2 | 4 | 8)
                && x.w % pool_factor == 0
                && x.h % pool_factor == 0,
            "VAE pool requires divisible dimensions, factor 1/2/4/8"
        );
        let local = std::env::var("ANIMA_VAE_LOCAL_CELLS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?;
        ensure!(
            local.is_none_or(|r| r <= 2
                && pool_factor == 8
                && x.w % 32 == 0
                && g.vae_packed_kv
                && g.vae_queries == 32
                && !g.vae_half_pv
                && !g.vae_shared_tile),
            "VAE local cells requires pool8, packed32, latent width divisible by 32, full PV"
        );
        let pooled = pool_factor > 1;
        let pool_keys = m / (pool_factor * pool_factor);
        ensure!(!pooled || g.vae_packed_kv, "VAE pool requires packed KV");
        let (q, k, v) = if pooled {
            let pooled = g.alloc(pool_keys * 1152 * 2);
            let c = g.q.new_command_buffer();
            g.dispatch(
                c,
                "vae_pool_kv",
                &[&b.b, &pooled],
                &[&[x.w as u32, x.h as u32, pool_factor as u32]],
                size(pool_keys * 768, 1),
                256,
                false,
            );
            g.finish(c)?;
            (b.b.clone(), pooled.clone(), pooled)
        } else if g.vae_packed_kv {
            (b.b.clone(), b.b.clone(), b.b.clone())
        } else {
            let (q, k, v) = (
                g.alloc(m * 384 * 2),
                g.alloc(m * 384 * 2),
                g.alloc(m * 384 * 2),
            );
            objc::rc::autoreleasepool(|| -> Result<()> {
                let cmd = g.q.new_command_buffer();
                g.dispatch(
                    cmd,
                    "vae_split",
                    &[&b.b, &q, &k, &v],
                    &[&[m as u32]],
                    size(m * 384, 1),
                    256,
                    false,
                );
                self.observe();
                g.finish(cmd)?;
                Ok(())
            })?;
            (q, k, v)
        };
        drop(b);
        ensure!(
            !g.vae_shared_tile || (g.vae_packed_kv && g.vae_queries == 32),
            "shared tile requires packed 32 queries"
        );
        ensure!(
            !g.vae_half_pv || (g.vae_packed_kv && g.vae_queries == 32 && !g.vae_shared_tile),
            "VAE mixed PV requires packed 32 queries without shared tile"
        );
        let kernel = if g.vae_half_pv {
            "vae_attention_packed_mixed"
        } else if g.vae_shared_tile {
            "vae_attention_packed_shared"
        } else if g.vae_packed_kv {
            match g.vae_queries {
                24 => "vae_attention_packed24",
                48 => "vae_attention_packed48",
                _ => "vae_attention_packed",
            }
        } else {
            match g.vae_queries {
                32 => "vae_attention_group4",
                64 => "vae_attention_group8",
                _ => "vae_attention",
            }
        };
        let chunk = if g.vae_query_chunk == 0 {
            m
        } else {
            g.vae_query_chunk.min(m)
        };
        for start in (0..m).step_by(chunk) {
            objc::rc::autoreleasepool(|| -> Result<()> {
                let count = (m - start).min(chunk);
                let c = g.q.new_command_buffer();
                // One VAE attention head. Query and output slices move together,
                // while keys and values retain the entire original image.
                let offset = start * 384 * 2;
                if let Some(radius) = local {
                    g.dispatch_offsets(
                        c,
                        "vae_attention_local8",
                        &[&q, &k, &v, &out.b, &q],
                        &[offset * 3, 384 * 2, 768 * 2, offset, 0],
                        &[
                            &[count as u32, 1, pool_keys as u32],
                            &[x.w as u32, x.h as u32, start as u32, radius as u32],
                        ],
                        size(count.div_ceil(32), 1),
                        128,
                        true,
                    );
                } else {
                    g.dispatch_offsets(
                        c,
                        kernel,
                        &[&q, &k, &v, &out.b],
                        &if g.vae_packed_kv {
                            [offset * 3, 384 * 2, 768 * 2, offset]
                        } else {
                            [offset, 0, 0, offset]
                        },
                        &[&[count as u32, 1, pool_keys as u32]],
                        size(count.div_ceil(g.vae_queries), 1),
                        g.vae_queries * 4,
                        true,
                    );
                }
                self.observe();
                g.finish(c)?;
                Ok(())
            })?;
        }
        drop(q);
        drop(k);
        drop(v);
        let y = self.conv(&out, &format!("{key}.proj"), 1)?;
        self.add(&y, &x)?;
        Ok(y)
    }
    fn stage(
        &mut self,
        name: &str,
        images: Vec<Image>,
        mut f: impl FnMut(&mut Self, Image) -> Result<Image>,
    ) -> Result<Vec<Image>> {
        let t = Instant::now();
        if images.len() > 1 {
            *self.stage_weights.borrow_mut() = Some(HashMap::new());
            *self.stage_convs.borrow_mut() = Some(HashMap::new());
        }
        let out = images
            .into_iter()
            .map(|x| objc::rc::autoreleasepool(|| f(self, x)))
            .collect::<Result<Vec<_>>>();
        self.stage_weights.borrow_mut().take();
        self.stage_convs.borrow_mut().take();
        let out = out?;
        let x = &out[0];
        let row = json!({"stage":name,"seconds":t.elapsed().as_secs_f64(),"h":x.h,"w":x.w,"channels":x.c,"images":out.len(),"observed_peak_bytes":self.peak});
        eprintln!("{row}");
        self.trace.push(row);
        Ok(out)
    }

    fn decode_images(&mut self, mut images: Vec<Image>) -> Result<Vec<Image>> {
        images = self.stage("post_quant", images, |d, x| d.conv(&x, "conv2", 1))?;
        images = self.stage("input", images, |d, x| d.conv(&x, "decoder.conv1", 1))?;
        images = self.stage("middle.0", images, |d, x| d.residual(x, "decoder.middle.0"))?;
        images = self.stage("middle.1", images, |d, x| d.attn(x))?;
        images = self.stage("middle.2", images, |d, x| d.residual(x, "decoder.middle.2"))?;
        for i in 0..15 {
            let name = format!("decoder.upsamples.{i}");
            images = if [3, 7, 11].contains(&i) {
                self.stage(&name, images, |d, x| {
                    d.conv(&x, &format!("{name}.resample.1"), 2)
                })?
            } else {
                self.stage(&name, images, |d, x| d.residual(x, &name))?
            };
        }
        images = self.stage("head.norm", images, |d, x| {
            d.norm_inner(&x, "decoder.head.0.gamma", true, true)
        })?;
        self.stage("head.conv", images, |d, x| d.conv(&x, "decoder.head.2", 1))
    }

    fn new(g: &'a Gpu, st: SafeTensors<'a>) -> Self {
        Self {
            g,
            st,
            peak: 0,
            trace: Vec::new(),
            stage_weights: Default::default(),
            stage_convs: Default::default(),
            weight_loads: Default::default(),
            weight_hits: Default::default(),
        }
    }
}

fn decode_geometry(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(
        width > 0
            && height > 0
            && width % 16 == 0
            && height % 16 == 0
            && super::valid_image_extent(width, height),
        "invalid image size"
    );
    Ok((height / 8, width / 8))
}

fn latent_words(raw: &[u8], h: usize, w: usize, normalized: bool) -> Result<Vec<u16>> {
    ensure!(raw.len() == h * w * 16 * 4, "latent size");
    let means = [
        -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715,
        0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
    ];
    let stds = [
        2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652,
        1.5579, 1.6382, 1.1253, 2.8251, 1.916,
    ];
    let mut input = Vec::with_capacity(h * w * 16);
    for i in 0..h * w {
        for c in 0..16 {
            let ix = (c * h * w + i) * 4;
            let v = f32::from_le_bytes(raw[ix..ix + 4].try_into().unwrap());
            ensure!(v.is_finite(), "nonfinite latent");
            let x = if normalized {
                bf16::from_f32(v).to_f32() * stds[c] + means[c]
            } else {
                v
            };
            let word = f16::from_f32(x);
            ensure!(word.is_finite(), "latent outside FP16 range");
            input.push(word.to_bits());
        }
    }
    Ok(input)
}

fn rgb_values(
    x: &Image,
    width: usize,
    height: usize,
) -> Result<impl Iterator<Item = Result<f32>> + '_> {
    ensure!(x.h == height && x.w == width && x.c == 3, "output shape");
    let words = unsafe { std::slice::from_raw_parts(x.b.contents().cast::<u16>(), x.count()) };
    Ok(words.iter().map(|&v| {
        let z = f16::from_bits(v).to_f32();
        ensure!(z.is_finite(), "nonfinite VAE output");
        Ok((z / 2. + 0.5).clamp(0., 1.))
    }))
}
pub fn decode(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 5,
        "usage: anima-metal decode VAE_CHECKPOINT LATENT_F32 WIDTH HEIGHT OUTPUT_PNG"
    );
    let width: usize = args[2].parse()?;
    let height: usize = args[3].parse()?;
    let (h, w) = decode_geometry(width, height)?;
    let file = fs::File::open(&args[1])?;
    ensure!(
        file.metadata()?.len() == (h * w * 16 * 4) as u64,
        "latent size"
    );
    let input = latent_words(&fs::read(&args[1])?, h, w, true)?;
    let t = Instant::now();
    let g = Gpu::new_for("vae")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let mut d = Decoder::new(&g, SafeTensors::deserialize(&map)?);
    let x = Image {
        b: g.data(bytes(&input)),
        h,
        w,
        c: 16,
    };
    let setup = t.elapsed().as_secs_f64();
    let start = Instant::now();
    let x = d.decode_images(vec![x])?.pop().unwrap();
    let rgb: Vec<u8> = rgb_values(&x, width, height)?
        .map(|z| Ok((z? * 255.).round() as u8))
        .collect::<Result<_>>()?;
    let f = fs::File::create(&args[4])?;
    let mut encoder = png::Encoder::new(f, width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&rgb)?;
    writer.finish()?;
    println!(
        "{}",
        json!({"width":width,"height":height,"setup_seconds":setup,"decode_and_save_seconds":start.elapsed().as_secs_f64(),"observed_metal_peak_bytes":d.peak,"memory":crate::memory_report(),"fast_vae":g.fast_vae,"vae_reuse":g.vae_reuse,"vae_scoped_commands":g.vae_reuse,"vae_packed_kv":g.vae_packed_kv,"vae_pool_kv":std::env::var("ANIMA_VAE_POOL_KV").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(1)>1,"vae_strip_rows":std::env::var("ANIMA_VAE_STRIP_ROWS").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(0),"vae_local_cells":std::env::var("ANIMA_VAE_LOCAL_CELLS").ok().and_then(|s|s.parse::<usize>().ok()),"vae_pool_factor":std::env::var("ANIMA_VAE_POOL_KV").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(1),"vae_shared_tile":g.vae_shared_tile,"vae_half_pv":g.vae_half_pv,"vae_queries":g.vae_queries,"vae_query_chunk":g.vae_query_chunk,"precision":"FP16 storage / FP32 accumulation","png_bytes":fs::metadata(&args[4])?.len(),"trace":d.trace})
    );
    Ok(())
}

/// Decode unnormalized Wan21 latents directly to little-endian RGB F32.
/// All inputs are validated before Metal allocation or output publication.
pub(crate) fn decode_batch(args: &[String]) -> Result<()> {
    use std::io::Write;
    ensure!(
        args.len() == 6,
        "usage: decode-batch VAE LATENTS_F32 WIDTH HEIGHT COUNT RGB_F32"
    );
    let (width, height, count): (usize, usize, usize) =
        (args[2].parse()?, args[3].parse()?, args[4].parse()?);
    let (h, w) = decode_geometry(width, height)?;
    ensure!(
        (1..=32).contains(&count) && width * height * count <= 16 * 1024 * 1024,
        "decode batch exceeds 16 Mi pixels or 32 images"
    );
    let out = Path::new(&args[5]);
    ensure!(!out.exists(), "output already exists");
    let f = fs::File::open(&args[1])?;
    let stride = h * w * 16 * 4;
    ensure!(
        f.metadata()?.len() == (stride * count) as u64,
        "latent size"
    );
    let raw = fs::read(&args[1])?;
    let inputs = raw
        .chunks_exact(stride)
        .map(|x| latent_words(x, h, w, false))
        .collect::<Result<Vec<_>>>()?;
    ensure!(inputs.len() == count, "latent count");
    drop(raw);
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    let g = Gpu::new_for("vae")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let mut d = Decoder::new(&g, SafeTensors::deserialize(&map)?);
    let group = (1024 * 1024 / (width * height)).max(1);
    let start = Instant::now();
    let mut done = 0;
    for chunk in inputs.chunks(group) {
        let images = chunk
            .iter()
            .map(|v| Image {
                b: g.data(bytes(v)),
                h,
                w,
                c: 16,
            })
            .collect();
        let decoded = d.decode_images(images)?;
        for image in decoded {
            let rgb: Vec<f32> = rgb_values(&image, width, height)?.collect::<Result<_>>()?;
            tmp.write_all(bytes(&rgb))?;
            done += 1;
            eprintln!("decoded {done}/{count}");
        }
    }
    tmp.persist_noclobber(out)?;
    println!(
        "{}",
        json!({"images":count,"group_limit":group,"seconds":start.elapsed().as_secs_f64(),"weight_loads":d.weight_loads.get(),"weight_cache_hits":d.weight_hits.get(),"observed_metal_peak_bytes":d.peak,"memory":crate::memory_report()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_vae_input_layout_and_finite_preflight() -> Result<()> {
        let (h, w) = (2, 4);
        let raw: Vec<f32> = (0..h * w * 16).map(|i| i as f32 / 16.).collect();
        let words = latent_words(bytes(&raw), h, w, false)?;
        for i in 0..h * w {
            for c in 0..16 {
                assert_eq!(
                    f16::from_bits(words[i * 16 + c]).to_f32(),
                    raw[c * h * w + i]
                );
            }
        }
        let mut bad = raw.clone();
        for v in [f32::NAN, f32::INFINITY, 1e10] {
            bad[0] = v;
            assert!(latent_words(bytes(&bad), h, w, false).is_err());
        }
        assert!(latent_words(&bytes(&raw)[..4], h, w, false).is_err());
        assert!(decode_geometry(4097, 16).is_err());
        Ok(())
    }
    #[test]
    fn striped_norm_conv_matches_full_with_halos() -> Result<()> {
        let g = Gpu::new_for("vae")?;
        let (h, w, ci, co) = (13usize, 16usize, 8usize, 16usize);
        let make = |seed, n| {
            let a: Vec<u16> = noise(seed, n)
                .iter()
                .map(|v| f16::from_f32(*v).to_bits())
                .collect();
            g.data(bytes(&a))
        };
        let src = make(88, h * w * ci);
        let norm = make(89, ci);
        let weights = make(90, co * ci * 9);
        let bias = make(91, co);
        let a = g.alloc(h * w * ci * 2);
        let full = g.alloc(h * w * co * 2);
        let striped = g.alloc(h * w * co * 2);
        let band = g.alloc(7 * w * ci * 2);
        let cmd = g.q.new_command_buffer();
        g.dispatch(
            cmd,
            "vae_norm",
            &[&src, &norm, &a],
            &[&[(h * w) as u32, ci as u32], &[1]],
            size(h * w, 1),
            32,
            true,
        );
        g.dispatch(
            cmd,
            "vae_conv_wide",
            &[&a, &weights, &bias, &full],
            &[&[h as u32, w as u32, ci as u32, co as u32, 3, 1]],
            size(co.div_ceil(64), (h * w).div_ceil(64)),
            128,
            true,
        );
        g.finish(cmd)?;
        for start in (0..h).step_by(5) {
            let end = (start + 5).min(h);
            let first = start.saturating_sub(1);
            let last = (end + 1).min(h);
            let count = last - first;
            let cmd = g.q.new_command_buffer();
            g.dispatch_offsets(
                cmd,
                "vae_norm",
                &[&src, &norm, &band],
                &[first * w * ci * 2, 0, 0],
                &[&[(count * w) as u32, ci as u32], &[1]],
                size(count * w, 1),
                32,
                true,
            );
            g.dispatch_offsets(
                cmd,
                "vae_conv_stripe",
                &[&band, &weights, &bias, &striped],
                &[0, 0, 0, start * w * co * 2],
                &[
                    &[count as u32, w as u32, ci as u32, co as u32, 3, 1],
                    &[(start - first) as u32, (end - start) as u32],
                ],
                size(co.div_ceil(64), ((end - start) * w).div_ceil(64)),
                128,
                true,
            );
            g.finish(cmd)?;
        }
        let x = unsafe { std::slice::from_raw_parts(full.contents().cast::<u16>(), h * w * co) };
        let y = unsafe { std::slice::from_raw_parts(striped.contents().cast::<u16>(), h * w * co) };
        assert_eq!(x, y);
        Ok(())
    }
    #[test]
    fn pooled_kv_preserves_full_queries_and_uniform_cells() -> Result<()> {
        let g = Gpu::new()?;
        let (w, h) = (8usize, 8usize);
        let m = w * h;
        let mut raw = vec![0u16; m * 1152];
        for t in 0..m {
            let cell = (t / w / 4) * (w / 4) + (t % w / 4);
            for c in 768..1152 {
                raw[t * 1152 + c] = f16::from_f32(cell as f32 / 16.).to_bits();
            }
        }
        let src = g.data(bytes(&raw));
        let kv = g.alloc(m / 4 * 1152 * 2);
        let kv4 = g.alloc(m / 16 * 1152 * 2);
        let pool4 = g.alloc(m * 384 * 2);
        let dense = g.alloc(m * 384 * 2);
        let pooled = g.alloc(m * 384 * 2);
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "vae_pool_kv",
            &[&src, &kv],
            &[&[w as u32, h as u32, 2]],
            size(m / 4 * 768, 1),
            256,
            false,
        );
        g.dispatch(
            c,
            "vae_pool_kv",
            &[&src, &kv4],
            &[&[w as u32, h as u32, 4]],
            size(m / 16 * 768, 1),
            256,
            false,
        );
        for (k, v, out, count) in [
            (&src, &src, &dense, m),
            (&kv, &kv, &pooled, m / 4),
            (&kv4, &kv4, &pool4, m / 16),
        ] {
            g.dispatch_offsets(
                c,
                "vae_attention_packed",
                &[&src, k, v, out],
                &[0, 384 * 2, 768 * 2, 0],
                &[&[m as u32, 1, count as u32]],
                size(m / 32, 1),
                128,
                true,
            );
        }
        g.finish(c)?;
        let a = unsafe { std::slice::from_raw_parts(dense.contents().cast::<u16>(), m * 384) };
        let b = unsafe { std::slice::from_raw_parts(pooled.contents().cast::<u16>(), m * 384) };
        assert_eq!(a, b);
        assert_eq!(a, unsafe {
            std::slice::from_raw_parts(pool4.contents().cast::<u16>(), m * 384)
        });
        assert!(b.iter().all(|&v| v == f16::from_f32(1.5 / 16.).to_bits()));
        Ok(())
    }
    #[test]
    fn local8_preserves_cell_mass_and_query_offset() -> Result<()> {
        let g = Gpu::new()?;
        let (w, h) = (64usize, 16usize);
        let m = w * h;
        let keys = m / 64;
        let mut raw = vec![0u16; m * 1152];
        for t in 0..m {
            let cell = (t / w / 8) * (w / 8) + (t % w / 8);
            for c in 0..384 {
                raw[t * 1152 + c] = f16::from_f32(0.125).to_bits();
                raw[t * 1152 + 384 + c] = f16::from_f32((cell as f32 - 7.) / 64.).to_bits();
                raw[t * 1152 + 768 + c] = f16::from_f32(cell as f32 / 32.).to_bits();
            }
        }
        let src = g.data(bytes(&raw));
        let kv = g.alloc(keys * 1152 * 2);
        let dense = g.alloc(m * 384 * 2);
        let local = g.alloc(m * 384 * 2);
        let c = g.q.new_command_buffer();
        g.dispatch(
            c,
            "vae_pool_kv",
            &[&src, &kv],
            &[&[w as u32, h as u32, 8]],
            size(keys * 768, 1),
            256,
            false,
        );
        g.dispatch_offsets(
            c,
            "vae_attention_packed",
            &[&src, &src, &src, &dense],
            &[0, 768, 1536, 0],
            &[&[m as u32, 1, m as u32]],
            size(m / 32, 1),
            128,
            true,
        );
        g.finish(c)?;
        for radius in [0, 1, 2] {
            for start in (0..m).step_by(128) {
                let c = g.q.new_command_buffer();
                g.dispatch_offsets(
                    c,
                    "vae_attention_local8",
                    &[&src, &kv, &kv, &local, &src],
                    &[start * 1152 * 2, 768, 1536, start * 384 * 2, 0],
                    &[
                        &[128, 1, keys as u32],
                        &[w as u32, h as u32, start as u32, radius],
                    ],
                    size(4, 1),
                    128,
                    true,
                );
                g.finish(c)?;
            }
            let a = unsafe { std::slice::from_raw_parts(dense.contents().cast::<u16>(), m * 384) };
            let b = unsafe { std::slice::from_raw_parts(local.contents().cast::<u16>(), m * 384) };
            assert!(a.iter().zip(b).all(|(&x, &y)| (f16::from_bits(x).to_f32()
                - f16::from_bits(y).to_f32())
            .abs()
                <= 0.0005));
        }
        Ok(())
    }
    #[test]
    fn packed_attention_tiles_and_shared_memory_match() -> Result<()> {
        // Odd tail exercises masked lanes and the packed Q offset in the second chunk.
        let g = Gpu::new()?;
        let m = 97usize;
        let words: Vec<u16> = noise(715, m * 1152)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let packed = g.data(bytes(&words));
        let y = g.alloc(m * 384 * 2);
        let mut reference = Vec::new();
        for (kernel, queries) in [
            ("vae_attention_packed", 32usize),
            ("vae_attention_packed24", 24),
            ("vae_attention_packed48", 48),
            ("vae_attention_packed_shared", 32),
        ] {
            for start in (0..m).step_by(64) {
                let count = (m - start).min(64);
                objc::rc::autoreleasepool(|| -> Result<()> {
                    let c = g.q.new_command_buffer();
                    g.dispatch_offsets(
                        c,
                        kernel,
                        &[&packed, &packed, &packed, &y],
                        &[start * 1152 * 2, 384 * 2, 768 * 2, start * 384 * 2],
                        &[&[count as u32, 1, m as u32]],
                        size(count.div_ceil(queries), 1),
                        queries * 4,
                        true,
                    );
                    g.finish(c)?;
                    Ok(())
                })?;
            }
            let got = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), m * 384) };
            if reference.is_empty() {
                reference = got.to_vec();
            }
            assert_eq!(got, reference.as_slice(), "{kernel}");
        }
        assert!(reference.iter().all(|&x| f16::from_bits(x).is_finite()));
        Ok(())
    }
}
