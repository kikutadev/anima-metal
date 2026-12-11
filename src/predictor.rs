//! Resident, exact DiT velocity predictor for an external flow sampler.
use super::*;
use std::io::{BufRead, Read, Write};

struct Request {
    width: usize,
    height: usize,
    tokens: usize,
    sigma: f32,
}
impl Request {
    fn parse(line: &[u8]) -> Result<Self> {
        let value: Value = serde_json::from_slice(line)?;
        let obj = value
            .as_object()
            .context("predictor header must be an object")?;
        ensure!(obj.len() == 4, "unexpected predictor fields");
        let dim = |key: &str| -> Result<usize> {
            Ok(usize::try_from(
                obj.get(key)
                    .and_then(Value::as_u64)
                    .context("invalid predictor dimension")?,
            )?)
        };
        let r = Self {
            width: dim("width")?,
            height: dim("height")?,
            tokens: dim("tokens")?,
            sigma: obj
                .get("sigma")
                .and_then(Value::as_f64)
                .context("invalid sigma")? as f32,
        };
        r.validate()?;
        Ok(r)
    }
    fn validate(&self) -> Result<()> {
        config::validate_dimensions(self.width, self.height, 1)?;
        ensure!((1..=4096).contains(&self.tokens), "invalid context tokens");
        ensure!(
            self.sigma.is_finite() && (0. ..=1.).contains(&self.sigma),
            "invalid flow sigma"
        );
        Ok(())
    }
}
struct Geometry {
    h: usize,
    w: usize,
    work: Work,
    latent: Buffer,
    patch: Buffer,
    vel: Buffer,
    te: Buffer,
    th: Buffer,
}
impl Geometry {
    fn new(g: &Gpu, r: &Request, ctx: &[u8]) -> Result<Self> {
        let (h, w) = (r.height / 8, r.width / 8);
        let m = h * w / 4;
        let mut work = Work::allocate(g, ctx, m, r.tokens)?;
        let (cos, sin) = rope_at_reference(h / 2, w / 2, 0);
        work.cos = g.data(bytes(&cos));
        work.sin = g.data(bytes(&sin));
        Ok(Self {
            h,
            w,
            work,
            latent: g.alloc(h * w * 16 * 4),
            patch: g.alloc(m * 68 * 2),
            vel: g.alloc(m * 64 * 2),
            te: g.alloc(D * 2),
            th: g.alloc(D * 2),
        })
    }
    fn matches(&self, r: &Request) -> bool {
        self.h * 8 == r.height && self.w * 8 == r.width && self.work.s == r.tokens
    }
}
// Preserve the unprojected cross-attention weights; cache at most two
// distinct contexts (normally positive and negative) across sampler calls.
struct ContextCache {
    raw: Vec<u8>,
    kv: Vec<Kv>,
}
fn unpack_velocity(words: &[u16], h: usize, w: usize) -> Vec<f32> {
    (0..16 * h * w)
        .map(|i| {
            let (c, y, x) = (i / (h * w), (i / w) % h, i % w);
            let t = (y / 2) * (w / 2) + x / 2;
            let k = ((y % 2) * 2 + x % 2) * 16 + c;
            bf16::from_bits(words[t * 64 + k]).to_f32()
        })
        .collect()
}
pub(crate) fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 1,
        "usage: predict-server DIT [--lora=FILE --lora-scale=N]"
    );
    // External sampling always uses the exact fixed-grid arithmetic. Set
    // the policy explicitly rather than inheriting CLI research options.
    let env = Environment::capture();
    let specs = lora::specs(&env)?;
    for (k, _) in std::env::vars_os().filter(|(k, _)| k.to_string_lossy().starts_with("ANIMA_")) {
        std::env::remove_var(k);
    }
    for key in [
        "ANIMA_FUSED_GELU",
        "ANIMA_FUSED_RESIDUAL",
        "ANIMA_DIRECT_ATTN",
        "ANIMA_REUSE_ENCODER",
        "ANIMA_DIRECT_V",
        "ANIMA_ATTN_GROUP8",
        "ANIMA_WIDE_ATTN",
        "ANIMA_LARGE_TILES",
    ] {
        std::env::set_var(key, "1");
    }
    let mut g = Gpu::new_for("dit")?;
    let mut input = std::io::stdin().lock();
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    // Load on the first actual request, then reuse the model until EOF.
    let mut model: Option<Denoiser> = None;
    let mut originals = Vec::new();
    let mut cache: std::collections::VecDeque<ContextCache> = Default::default();
    let mut geometry: Option<Geometry> = None;
    output.write_all(b"ready\n")?;
    output.flush()?;
    let mut evaluations = 0u64;
    let mut hits = 0u64;
    loop {
        let mut line = Vec::new();
        if input.by_ref().take(4097).read_until(b'\n', &mut line)? == 0 {
            break;
        }
        ensure!(
            line.len() <= 4096 && line.last() == Some(&b'\n'),
            "invalid predictor header"
        );
        let r = Request::parse(&line)?;
        let n = r.width / 8 * r.height / 8 * 16;
        let mut latent = vec![0u8; n * 4];
        input.read_exact(&mut latent)?;
        ensure!(
            latent
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
            "nonfinite latent input"
        );
        let mut ctx = vec![0u8; r.tokens * 2048];
        input.read_exact(&mut ctx)?;
        ensure!(
            ctx.chunks_exact(2)
                .all(|v| bf16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).is_finite()),
            "nonfinite context input"
        );
        let response = objc::rc::autoreleasepool(|| -> Result<Vec<f32>> {
            if !geometry.as_ref().is_some_and(|v| v.matches(&r)) {
                geometry = None;
                geometry = Some(Geometry::new(&g, &r, &ctx)?);
            }
            let geo = geometry.as_ref().unwrap();
            if model.is_none() {
                let map = unsafe { Mmap::map(&fs::File::open(&args[0])?)? };
                let w = Weights {
                    st: SafeTensors::deserialize(&map)?,
                };
                if !specs.is_empty() {
                    g.lora = Some(lora::AdapterSet::load(&specs, &w.st)?);
                }
                let loaded = Denoiser::load(&g, &w, &geo.work, None, 16, None)?;
                if let Some(a) = &g.lora {
                    eprintln!("LoRA: {}", a.report_for(lora::Scope::DiT)?);
                }
                g.lora = None;
                originals = loaded.blocks.iter().map(|b| b.ca.kv.clone()).collect();
                model = Some(loaded);
            }
            let model = model.as_mut().unwrap();
            if let Some(i) = cache.iter().position(|c| c.raw == ctx) {
                let entry = cache.remove(i).unwrap();
                cache.push_front(entry);
                hits += 1;
            } else {
                let stored = ctx
                    .chunks_exact(2048)
                    .rposition(|row| {
                        row.chunks_exact(2)
                            .any(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7fff != 0)
                    })
                    .map_or(1, |i| i + 1)
                    .div_ceil(32)
                    .saturating_mul(32)
                    .min(r.tokens);
                // The workspace can be reused across prompts of equal length.
                // Project directly from the current context, not the old buffer.
                let current = g.fp16_from_bf16(&ctx);
                let mut kv = Vec::with_capacity(model.blocks.len());
                for (b, weights) in model.blocks.iter_mut().zip(&originals) {
                    b.ca.kv = weights.clone();
                    let c = geo.work.project_text(
                        &g,
                        &b.ca,
                        &current,
                        r.tokens,
                        stored,
                        &geo.work.proj,
                    )?;
                    kv.push(Kv::Cached {
                        k: c.k,
                        v: c.v,
                        stored: c.stored,
                    });
                }
                cache.push_front(ContextCache { raw: ctx, kv });
                cache.truncate(2);
            }
            for (b, kv) in model.blocks.iter_mut().zip(&cache[0].kv) {
                b.ca.kv = kv.clone();
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    latent.as_ptr(),
                    geo.latent.contents().cast::<u8>(),
                    latent.len(),
                );
            }
            denoise_step::execute(
                &g,
                model,
                &geo.work,
                denoise_step::StepBuffers {
                    latent: &geo.latent,
                    patch: &geo.patch,
                    vel: &geo.vel,
                    te: &geo.te,
                    th: &geo.th,
                    er: None,
                    negative_vel: None,
                    guidance: 1.,
                    predict_only: true,
                },
                denoise_step::StepPolicy {
                    h: geo.h,
                    ww: geo.w,
                    i: 0,
                    steps: 1,
                    sigmas: &[r.sigma, 0.],
                    history_start: 0,
                    merge_blocks: 0,
                    step_sparse: 0.,
                    edge_budget: 0.,
                    full_sparse_active: false,
                    roi: None,
                    mlp_similarity: None,
                    block_chunk: 2,
                },
                &mut Default::default(),
            )?;
            let words = unsafe { std::slice::from_raw_parts(geo.vel.contents().cast::<u16>(), n) };
            let out = unpack_velocity(words, geo.h, geo.w);
            ensure!(out.iter().all(|x| x.is_finite()), "nonfinite velocity");
            Ok(out)
        })?;
        output.write_all(bytes(&response))?;
        output.flush()?;
        evaluations += 1;
    }
    eprintln!(
        "{}",
        json!({"evaluations":evaluations,"context_cache_hits":hits,"memory":memory_report()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn patch_order_matches_channel_major() {
        let words = (0..128)
            .map(|x| bf16::from_f32(x as f32).to_bits())
            .collect::<Vec<_>>();
        let v = unpack_velocity(&words, 2, 4);
        assert_eq!(&v[..8], &[0., 16., 64., 80., 32., 48., 96., 112.]);
        assert_eq!(&v[8..16], &[1., 17., 65., 81., 33., 49., 97., 113.]);
    }
    #[test]
    fn header_bounds() {
        for (w, t, s) in [
            (256, 512, 0.5),
            (17, 512, 0.5),
            (256, 0, 0.5),
            (256, 4097, 0.5),
            (256, 512, 1.1),
        ] {
            let r = Request {
                width: w,
                height: 256,
                tokens: t,
                sigma: s,
            };
            assert_eq!(r.validate().is_ok(), w == 256 && t == 512 && s == 0.5);
        }
    }
}
