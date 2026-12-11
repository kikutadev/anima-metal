use super::*;
use tokenizers::Tokenizer;
const TD: usize = 1024;
struct TextOps<'a> {
    g: &'a Gpu,
    st: SafeTensors<'a>,
    peak: u64,
}
impl<'a> TextOps<'a> {
    fn get(&self, key: &str, shape: &[usize]) -> Result<Buffer> {
        let t = self.st.tensor(key).with_context(|| key.to_owned())?;
        ensure!(
            t.dtype() == Dtype::BF16 && t.shape() == shape,
            "invalid {key}"
        );
        if let Some(adapters) = &self.g.lora {
            if let Some(buf) = adapters.fold(self.g, key, &t, false)? {
                return Ok(buf);
            }
        }
        Ok(self.g.data(t.data()))
    }
    fn embedding(&self, key: &str, ids: &[u32], vocab: usize) -> Result<Buffer> {
        let t = self.st.tensor(key).with_context(|| key.to_owned())?;
        ensure!(
            t.dtype() == Dtype::BF16 && t.shape() == [vocab, TD],
            "embedding shape"
        );
        let mut v = Vec::with_capacity(ids.len() * TD);
        for &id in ids {
            let i = id as usize;
            ensure!(i < vocab, "token id exceeds vocabulary");
            for b in t.data()[i * TD * 2..(i + 1) * TD * 2].chunks_exact(2) {
                v.push(bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32());
            }
        }
        Ok(self.g.data(bytes(&v)))
    }
    fn linear(
        &self,
        c: &CommandBufferRef,
        x: &Buffer,
        key: &str,
        m: usize,
        n: usize,
        k: usize,
        bias: bool,
    ) -> Result<Buffer> {
        ensure!(k % 32 == 0, "linear alignment");
        let w = self.get(&format!("{key}.weight"), &[n, k])?;
        let y = self.g.alloc(m * n * 4);
        self.g.dispatch(
            c,
            "text_gemm",
            &[x, &w, &y],
            &[&[m as u32, n as u32, k as u32]],
            size(n.div_ceil(64), m.div_ceil(32)),
            128,
            true,
        );
        if bias {
            let b = self.get(&format!("{key}.bias"), &[n])?;
            self.g.dispatch(
                c,
                "text_bias",
                &[&y, &b],
                &[&[m as u32, n as u32]],
                size(m * n, 1),
                256,
                false,
            );
        }
        Ok(y)
    }
    fn norm(
        &self,
        c: &CommandBufferRef,
        x: &Buffer,
        key: &str,
        m: usize,
        n: usize,
    ) -> Result<Buffer> {
        let w = self.get(&format!("{key}.weight"), &[n])?;
        let y = self.g.alloc(m * n * 4);
        self.g.dispatch(
            c,
            "text_norm",
            &[x, &w, &y],
            &[&[m as u32, n as u32]],
            size(m, 1),
            32,
            true,
        );
        Ok(y)
    }
    fn add(&self, c: &CommandBufferRef, x: &Buffer, y: &Buffer, n: usize) {
        self.g.dispatch(
            c,
            "text_add",
            &[x, y],
            &[&[n as u32]],
            size(n, 1),
            256,
            false,
        );
    }
    fn attention(
        &self,
        c: &CommandBufferRef,
        x: &Buffer,
        context: &Buffer,
        p: &str,
        m: usize,
        n: usize,
        qh: usize,
        kh: usize,
        d: usize,
        causal: bool,
        qr: &(Buffer, Buffer),
        kr: &(Buffer, Buffer),
    ) -> Result<Buffer> {
        let q = self.linear(c, x, &format!("{p}.q_proj"), m, qh * d, TD, false)?;
        let k = self.linear(c, context, &format!("{p}.k_proj"), n, kh * d, TD, false)?;
        let v = self.linear(c, context, &format!("{p}.v_proj"), n, kh * d, TD, false)?;
        let qw = self.get(&format!("{p}.q_norm.weight"), &[d])?;
        let kw = self.get(&format!("{p}.k_norm.weight"), &[d])?;
        self.g.dispatch(
            c,
            "text_rope",
            &[&q, &qw, &qr.0, &qr.1],
            &[&[m as u32, n as u32, qh as u32, kh as u32, d as u32, 0]],
            size(m * qh, 1),
            32,
            true,
        );
        self.g.dispatch(
            c,
            "text_rope",
            &[&k, &kw, &kr.0, &kr.1],
            &[&[n as u32, n as u32, kh as u32, kh as u32, d as u32, 0]],
            size(n * kh, 1),
            32,
            true,
        );
        let y = self.g.alloc(m * qh * d * 4);
        self.g.dispatch(
            c,
            "text_attention",
            &[&q, &k, &v, &y],
            &[&[
                m as u32,
                n as u32,
                qh as u32,
                kh as u32,
                d as u32,
                u32::from(causal),
            ]],
            size(m * qh, 1),
            32,
            true,
        );
        self.linear(c, &y, &format!("{p}.o_proj"), m, TD, qh * d, false)
    }
    fn observe(&mut self) {
        self.peak = self.peak.max(self.g.d.current_allocated_size());
    }
    fn qwen(&mut self, ids: &[u32]) -> Result<Buffer> {
        let m = ids.len();
        let x = self.embedding("model.embed_tokens.weight", ids, 151936)?;
        let r = make_rope(self.g, m, 128, 1_000_000.);
        for i in 0..28 {
            objc::rc::autoreleasepool(|| -> Result<()> {
                let p = format!("model.layers.{i}");
                let g = self.g;
                let c = g.q.new_command_buffer();
                let h = self.norm(c, &x, &format!("{p}.input_layernorm"), m, TD)?;
                let a = self.attention(
                    c,
                    &h,
                    &h,
                    &format!("{p}.self_attn"),
                    m,
                    m,
                    16,
                    8,
                    128,
                    true,
                    &r,
                    &r,
                )?;
                self.add(c, &x, &a, m * TD);
                let h = self.norm(c, &x, &format!("{p}.post_attention_layernorm"), m, TD)?;
                let a = self.linear(c, &h, &format!("{p}.mlp.gate_proj"), m, 3072, TD, false)?;
                let b = self.linear(c, &h, &format!("{p}.mlp.up_proj"), m, 3072, TD, false)?;
                g.dispatch(
                    c,
                    "text_swiglu",
                    &[&a, &b],
                    &[&[(m * 3072) as u32]],
                    size(m * 3072, 1),
                    256,
                    false,
                );
                let a = self.linear(c, &a, &format!("{p}.mlp.down_proj"), m, TD, 3072, false)?;
                self.add(c, &x, &a, m * TD);
                self.observe();
                g.finish(c)?;
                Ok(())
            })?;
        }
        objc::rc::autoreleasepool(|| -> Result<Buffer> {
            let g = self.g;
            let c = g.q.new_command_buffer();
            let y = self.norm(c, &x, "model.norm", m, TD)?;
            self.observe();
            g.finish(c)?;
            Ok(y)
        })
    }
    fn adapter(&mut self, source: &Buffer, source_tokens: usize, ids: &[u32]) -> Result<Buffer> {
        let m = ids.len();
        let n = source_tokens;
        let p = if self.st.tensor("net.llm_adapter.embed.weight").is_ok() {
            "net.llm_adapter"
        } else {
            "model.diffusion_model.llm_adapter"
        };
        let x = self.embedding(&format!("{p}.embed.weight"), ids, 32128)?;
        let qr = make_rope(self.g, m, 64, 10000.);
        let kr = make_rope(self.g, n, 64, 10000.);
        for i in 0..6 {
            objc::rc::autoreleasepool(|| -> Result<()> {
                let p = format!("{p}.blocks.{i}");
                let g = self.g;
                let c = g.q.new_command_buffer();
                let h = self.norm(c, &x, &format!("{p}.norm_self_attn"), m, TD)?;
                let a = self.attention(
                    c,
                    &h,
                    &h,
                    &format!("{p}.self_attn"),
                    m,
                    m,
                    16,
                    16,
                    64,
                    false,
                    &qr,
                    &qr,
                )?;
                self.add(c, &x, &a, m * TD);
                let h = self.norm(c, &x, &format!("{p}.norm_cross_attn"), m, TD)?;
                let a = self.attention(
                    c,
                    &h,
                    source,
                    &format!("{p}.cross_attn"),
                    m,
                    n,
                    16,
                    16,
                    64,
                    false,
                    &qr,
                    &kr,
                )?;
                self.add(c, &x, &a, m * TD);
                let h = self.norm(c, &x, &format!("{p}.norm_mlp"), m, TD)?;
                let a = self.linear(c, &h, &format!("{p}.mlp.0"), m, 4096, TD, true)?;
                g.dispatch(
                    c,
                    "text_gelu",
                    &[&a],
                    &[&[(m * 4096) as u32]],
                    size(m * 4096, 1),
                    256,
                    false,
                );
                let a = self.linear(c, &a, &format!("{p}.mlp.2"), m, TD, 4096, true)?;
                self.add(c, &x, &a, m * TD);
                self.observe();
                g.finish(c)?;
                Ok(())
            })?;
        }
        objc::rc::autoreleasepool(|| -> Result<Buffer> {
            let g = self.g;
            let c = g.q.new_command_buffer();
            let a = self.linear(c, &x, &format!("{p}.out_proj"), m, TD, TD, true)?;
            let y = self.norm(c, &a, &format!("{p}.norm"), m, TD)?;
            self.observe();
            g.finish(c)?;
            Ok(y)
        })
    }
}
fn make_rope(g: &Gpu, m: usize, d: usize, base: f32) -> (Buffer, Buffer) {
    let (mut c, mut s) = (Vec::with_capacity(m * d / 2), Vec::with_capacity(m * d / 2));
    for i in 0..m {
        for j in 0..d / 2 {
            let a = i as f32 / base.powf(2. * j as f32 / d as f32);
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    (g.data(bytes(&c)), g.data(bytes(&s)))
}
pub fn encode(args: &[String]) -> Result<()> {
    ensure!(args.len()==6,"usage: anima-metal encode QWEN_CHECKPOINT DIT_CHECKPOINT QWEN_TOKENIZER_JSON T5_TOKENIZER_JSON PROMPT_FILE OUTPUT_CONTEXT");
    let t = Instant::now();
    let p = fs::read_to_string(&args[4])?;
    let p = p.trim();
    let qtok = Tokenizer::from_file(&args[2]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ttok = Tokenizer::from_file(&args[3]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut q = qtok
        .encode(p, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    if q.is_empty() {
        q.push(151643);
    }
    let ids = ttok
        .encode(p, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    ensure!(
        !ids.is_empty() && q.len() <= 4096 && ids.len() <= 4096,
        "invalid prompt token count"
    );
    let mut g = Gpu::new_for("text")?;
    let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
    let mut text = TextOps {
        g: &g,
        st: SafeTensors::deserialize(&map)?,
        peak: 0,
    };
    let q0 = Instant::now();
    let source = text.qwen(&q)?;
    let qsec = q0.elapsed().as_secs_f64();
    let qpeak = text.peak;
    drop(text);
    drop(map);
    let map = unsafe { Mmap::map(&fs::File::open(&args[1])?)? };
    let st = SafeTensors::deserialize(&map)?;
    let specs = lora::specs(&Environment::capture())?;
    if !specs.is_empty() {
        g.lora = Some(lora::AdapterSet::load(&specs, &st)?);
    }
    let mut adapter = TextOps { g: &g, st, peak: 0 };
    let a0 = Instant::now();
    let result = adapter.adapter(&source, q.len(), &ids)?;
    let asec = a0.elapsed().as_secs_f64();
    let n = ids.len().max(512);
    let mut out = vec![0u16; n * TD];
    let val =
        unsafe { std::slice::from_raw_parts(result.contents().cast::<f32>(), ids.len() * TD) };
    ensure!(val.iter().all(|x| x.is_finite()), "nonfinite text context");
    for (i, &v) in val.iter().enumerate() {
        out[i] = bf16::from_f32(v).to_bits();
    }
    fs::write(&args[5], bytes(&out))?;
    println!(
        "{}",
        json!({"qwen_ids":q,"t5_ids":ids,"context_tokens":n,"qwen_seconds":qsec,"adapter_seconds":asec,"total_seconds":t.elapsed().as_secs_f64(),"observed_metal_peak_bytes":qpeak.max(adapter.peak),"lora":g.lora.as_ref().map(|a|a.report_for(lora::Scope::Text)).transpose()?,"memory":crate::memory_report()})
    );
    Ok(())
}
