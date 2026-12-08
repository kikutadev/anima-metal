//! Typed generation configuration. The CLI/environment is read at the process boundary.
use super::*;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

#[derive(Default)]
pub(crate) struct Environment(HashMap<OsString, OsString>);
impl Environment {
    pub(crate) fn capture() -> Self {
        Self(
            std::env::vars_os()
                .filter(|(key, _)| key.to_string_lossy().starts_with("ANIMA_"))
                .collect(),
        )
    }
    pub(crate) fn var_os(&self, key: &str) -> Option<OsString> {
        self.0.get(OsStr::new(key)).cloned()
    }
    pub(crate) fn var(&self, key: &str) -> std::result::Result<String, std::env::VarError> {
        self.var_os(key)
            .ok_or(std::env::VarError::NotPresent)?
            .into_string()
            .map_err(std::env::VarError::NotUnicode)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SamplerKind {
    Euler,
    ErSde,
}
impl SamplerKind {
    pub(crate) fn schedule(self, steps: usize, strength: Option<f32>) -> Vec<f32> {
        let mut sigmas = match self {
            Self::Euler => simple_sigmas(steps),
            Self::ErSde => sampler::sigmas(steps),
        };
        if let Some(strength) = strength {
            let ratio = strength / sigmas[0];
            for sigma in &mut sigmas {
                *sigma *= ratio;
            }
        }
        sigmas
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::ErSde => "er_sde",
        }
    }
}

pub(crate) struct Refinement {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) strength: f32,
    path: PathBuf,
}
pub(crate) struct LoadedRefinement {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) strength: f32,
    pub(crate) raw: Vec<u8>,
}
impl Refinement {
    pub(crate) fn load(self) -> Result<LoadedRefinement> {
        let raw = fs::read(&self.path)?;
        ensure!(
            raw.len() == self.width * self.height,
            "refine latent size mismatch"
        );
        ensure!(
            raw.chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
            "nonfinite source latent"
        );
        Ok(LoadedRefinement {
            width: self.width,
            height: self.height,
            strength: self.strength,
            raw,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GridTransition {
    Double,
    Dct { a: usize, b: usize },
}

pub(crate) struct ResolutionPlan {
    pub(crate) low_steps: usize,
    pub(crate) mid: bool,
    pub(crate) ratio: String,
    pub(crate) low_ratio: String,
    low_num: usize,
    low_den: usize,
    mid_num: usize,
    mid_den: usize,
    first_a: usize,
    first_b: usize,
    last_a: usize,
    last_b: usize,
}

impl ResolutionPlan {
    pub(crate) fn middle_grid(&self, h: usize, w: usize) -> (usize, usize) {
        (
            h * self.mid_num / self.mid_den,
            w * self.mid_num / self.mid_den,
        )
    }

    // Dimensions are latent pixels (one eighth of the image dimensions).
    pub(crate) fn grid(&self, h: usize, w: usize, step: usize) -> (usize, usize) {
        if step < self.low_steps {
            (
                h * self.low_num / self.low_den,
                w * self.low_num / self.low_den,
            )
        } else if self.mid && step == self.low_steps {
            self.middle_grid(h, w)
        } else {
            (h, w)
        }
    }
    pub(crate) fn transition(&self, step: usize) -> Option<GridTransition> {
        if self.low_steps == 0 {
            None
        } else if step == self.low_steps {
            Some(if self.mid {
                GridTransition::Dct {
                    a: self.first_a,
                    b: self.first_b,
                }
            } else {
                GridTransition::Double
            })
        } else if self.mid && step == self.low_steps + 1 {
            Some(GridTransition::Dct {
                a: self.last_a,
                b: self.last_b,
            })
        } else {
            None
        }
    }
}

pub(crate) struct DenoiseOptions {
    pub(crate) resolution: ResolutionPlan,
    pub(crate) refine: Option<Refinement>,
    pub(crate) refine_anchor: f32,
    pub(crate) roi: Option<[f32; 4]>,
    pub(crate) rope_reference: usize,
    pub(crate) rope_spectral: bool,
    pub(crate) mlp_similarity: Option<f32>,
    pub(crate) merge_blocks: usize,
    pub(crate) mlp_compact: bool,
    pub(crate) mlp_sort: bool,
    pub(crate) mlp_energy: f32,
    pub(crate) final_half_pv: bool,
    pub(crate) budget: f32,
    pub(crate) sparse_budget: f32,
    pub(crate) full_sparse_steps: usize,
    pub(crate) cohesion: f32,
    pub(crate) spatial: bool,
    pub(crate) edge_budget: f32,
    pub(crate) mid_sparse: f32,
    pub(crate) pool_start: usize,
    pub(crate) pool_steps: usize,
    pub(crate) cache_enabled: bool,
    pub(crate) bits: u32,
    pub(crate) sampler: SamplerKind,
    pub(crate) block_chunk: usize,
    pub(crate) profile_first: bool,
    pub(crate) profile_final: bool,
    pub(crate) profile_self: bool,
}
impl DenoiseOptions {
    pub(crate) fn from_env(
        width: usize,
        height: usize,
        steps: usize,
        batch: bool,
        external_noise: bool,
    ) -> Result<Self> {
        let env = Environment::capture();
        let options = Self::parse(&env, width, height, steps, batch, external_noise)?;
        options.validate_backend(&BackendOptions::parse(&env)?, width, height)?;
        Ok(options)
    }
    pub(crate) fn parse(
        env: &Environment,
        width: usize,
        height: usize,
        steps: usize,
        batch: bool,
        external_noise: bool,
    ) -> Result<Self> {
        validate_dimensions(width, height, steps)?;
        ensure!(
            !batch || !external_noise,
            "batch does not accept external noise"
        );
        let low_steps: usize = env
            .var("ANIMA_PROGRESSIVE_LOW_STEPS")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        ensure!(
            low_steps == 0
                || (low_steps < steps && width % 32 == 0 && height % 32 == 0 && !external_noise),
            "progressive needs 1..steps-1 low steps, dimensions divisible by 32, no external noise"
        );
        let mid = env.var("ANIMA_PROGRESSIVE_MID").as_deref() == Ok("1");
        let ratio = env
            .var("ANIMA_PROGRESSIVE_MID_RATIO")
            .unwrap_or_else(|_| "3/4".into());
        let low_ratio = env
            .var("ANIMA_PROGRESSIVE_LOW_RATIO")
            .unwrap_or_else(|_| "1/2".into());
        let (low_num, low_den) = match low_ratio.as_str() {
            "1/2" => (1, 2),
            "3/8" => (3, 8),
            "1/4" => (1, 4),
            _ => bail!("invalid low ratio"),
        };
        ensure!(
            low_ratio == "1/2" || mid && ratio == "5/8" && low_steps > 0,
            "smaller low ratio requires mid 5/8"
        );
        let (mid_num, mid_den, first_a, first_b, last_a, last_b) = match ratio.as_str() {
            "3/4" => (3, 4, 2, 3, 3, 4),
            "5/8" => (
                5,
                8,
                if low_num == 3 {
                    3
                } else if low_den == 4 {
                    2
                } else {
                    4
                },
                5,
                5,
                8,
            ),
            _ => bail!("mid ratio must be 3/4 or 5/8"),
        };
        ensure!(
            mid || ratio == "3/4",
            "mid ratio requires --progressive-mid"
        );
        ensure!(!mid||(low_steps>0&&low_steps+1<steps&&width%(16*mid_den)==0&&height%(16*mid_den)==0),"mid stage needs low_steps+1<steps and dimensions divisible by 16 times the ratio denominator");
        let refine = env
            .var_os("ANIMA_REFINE_LATENT")
            .map(|path| -> Result<_> {
                ensure!(
                    !batch && low_steps == 0 && !mid && !external_noise,
                    "refine requires single denoise, no progressive/external noise"
                );
                let source = env
                    .var("ANIMA_REFINE_SOURCE")
                    .context("refine-source required")?;
                let (sw, sh) = source
                    .split_once('x')
                    .context("refine-source WIDTHxHEIGHT")?;
                let (sw, sh) = (sw.parse::<usize>()?, sh.parse::<usize>()?);
                ensure!(
                    sw >= 16
                        && sh >= 16
                        && sw % 16 == 0
                        && sh % 16 == 0
                        && sw <= width
                        && sh <= height
                        && sw * height == sh * width,
                    "refine source must be <= target, same aspect and multiples of 16"
                );
                let strength = env
                    .var("ANIMA_REFINE_STRENGTH")
                    .unwrap_or_else(|_| "0.2".into())
                    .parse::<f32>()?;
                ensure!(
                    strength.is_finite() && strength > 0. && strength <= 0.5,
                    "refine strength must be >0 and <=0.5"
                );
                Ok(Refinement {
                    width: sw,
                    height: sh,
                    strength,
                    path: path.into(),
                })
            })
            .transpose()?;
        ensure!(
            refine.is_some()
                || (env.var_os("ANIMA_REFINE_SOURCE").is_none()
                    && env.var_os("ANIMA_REFINE_STRENGTH").is_none()),
            "refine-latent required"
        );
        let refine_anchor: f32 = env
            .var("ANIMA_REFINE_ANCHOR")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        ensure!(
            refine_anchor.is_finite()
                && (0. ..=1.).contains(&refine_anchor)
                && (refine_anchor == 0.
                    || refine
                        .as_ref()
                        .is_some_and(|r| r.width * 2 == width && r.height * 2 == height)),
            "refine-anchor requires 2x refinement and strength 0..1"
        );
        let roi = env
            .var("ANIMA_FINAL_ROI")
            .ok()
            .map(|v| -> Result<[f32; 4]> {
                let a = v
                    .split(',')
                    .map(str::parse::<f32>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                ensure!(
                    a.len() == 4
                        && a.iter().all(|v| v.is_finite() && *v >= 0. && *v <= 1.)
                        && a[0] < a[2]
                        && a[1] < a[3],
                    "invalid final ROI"
                );
                Ok([a[0], a[1], a[2], a[3]])
            })
            .transpose()?;
        let rope_reference: usize = env
            .var("ANIMA_ROPE_REFERENCE")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        ensure!(
            rope_reference == 0
                || ((512..=3072).contains(&rope_reference)
                    && rope_reference % 16 == 0
                    && roi.is_none()),
            "rope-reference must be 0 or 512..3072 multiple of 16, without final ROI"
        );
        let rope_spectral = env.var("ANIMA_ROPE_SPECTRAL").as_deref() == Ok("1");
        ensure!(
            !rope_spectral || rope_reference > 0,
            "rope-spectral requires rope-reference"
        );
        let mlp_similarity = env
            .var("ANIMA_FINAL_MLP_SIMILARITY")
            .ok()
            .map(|v| v.parse::<f32>())
            .transpose()?;
        ensure!(
            mlp_similarity.is_none()
                || roi.is_some()
                    && mlp_similarity.is_some_and(|v| v.is_finite() && (0.5..=1.).contains(&v)),
            "MLP similarity requires ROI and threshold 0.5..1"
        );
        let merge_blocks: usize = env
            .var("ANIMA_FINAL_MERGE_BLOCKS")
            .unwrap_or_else(|_| "12".into())
            .parse()?;
        ensure!(
            (2..=24).contains(&merge_blocks)
                && (roi.is_none() || (width % 32 == 0 && height % 32 == 0)),
            "final ROI requires dimensions multiple of 32 and 2..24 merged blocks"
        );
        let profile_first = env.var("ANIMA_PROFILE_DIT").as_deref() == Ok("1");
        let profile_final = env.var("ANIMA_PROFILE_FINAL_DIT").as_deref() == Ok("1");
        let profile_self = env.var("ANIMA_PROFILE_SELF").as_deref() == Ok("1");
        ensure!(
            !profile_self || profile_final,
            "profile-self requires profile-final-dit"
        );
        let mlp_compact = env.var("ANIMA_FINAL_MLP_COMPACT").as_deref() == Ok("1");
        let mlp_sort = mlp_compact || env.var("ANIMA_FINAL_MLP_SORT").as_deref() == Ok("1");
        let mlp_energy = env
            .var("ANIMA_FINAL_MLP_ENERGY")
            .ok()
            .map(|v| v.parse::<f32>())
            .transpose()?
            .unwrap_or(0.);
        ensure!(
            mlp_energy.is_finite() && (0.0..=0.3).contains(&mlp_energy),
            "MLP activation energy budget must be 0..0.3"
        );
        ensure!(
            !mlp_sort || steps >= 2,
            "MLP sorting needs at least two steps"
        );
        let final_half_pv = env.var("ANIMA_FINAL_HALF_PV").as_deref() == Ok("1");
        let budget = env
            .var("ANIMA_FINAL_PV_BUDGET")
            .unwrap_or_else(|_| "0".into())
            .parse::<f32>()?;
        ensure!(
            budget.is_finite() && (0.0..=0.1).contains(&budget),
            "final PV budget must be 0..0.1"
        );
        let sparse_budget = env
            .var("ANIMA_FINAL_SPARSE_BUDGET")
            .unwrap_or_else(|_| "0".into())
            .parse::<f32>()?;
        let full_sparse_steps: usize = env
            .var("ANIMA_FULL_SPARSE_STEPS")
            .unwrap_or_else(|_| "1".into())
            .parse()?;
        let full_start = low_steps + usize::from(mid);
        ensure!(
        full_sparse_steps >= 1
            && full_sparse_steps <= steps - full_start
            && (full_sparse_steps == 1 || (sparse_budget > 0. && roi.is_none())),
        "full-sparse-steps must fit full-resolution stage; >1 requires sparse budget and no ROI"
    );
        let cohesion = env
            .var("ANIMA_FINAL_SPARSE_COHESION")
            .unwrap_or_else(|_| "0.5".into())
            .parse::<f32>()?;
        ensure!(
            sparse_budget.is_finite()
                && (0.0..=0.2).contains(&sparse_budget)
                && cohesion.is_finite()
                && (0.0..=1.).contains(&cohesion),
            "invalid sparse budget/cohesion"
        );
        let spatial = env.var("ANIMA_FINAL_SPARSE_SPATIAL").as_deref() == Ok("1");
        let edge_budget = env
            .var("ANIMA_FINAL_SPARSE_EDGE_BUDGET")
            .ok()
            .map(|v| v.parse::<f32>())
            .transpose()?
            .unwrap_or(sparse_budget);
        ensure!(
            edge_budget.is_finite() && edge_budget >= 0. && edge_budget <= sparse_budget,
            "invalid sparse edge budget"
        );
        let (h, ww) = (height / 8, width / 8);
        let mid_sparse = env
            .var("ANIMA_MID_SPARSE_BUDGET")
            .ok()
            .map(|v| v.parse::<f32>())
            .transpose()?
            .unwrap_or(0.);
        ensure!(
            mid_sparse.is_finite() && (0.0..=0.2).contains(&mid_sparse),
            "invalid mid sparse budget"
        );
        let mh = h * mid_num / mid_den;
        let mw = ww * mid_num / mid_den;
        ensure!(mid_sparse==0.||(mid&&spatial&&sparse_budget>0.&&mh%16==0&&mw%16==0&&(mh*mw/4)%256==0&&roi.is_none()),"mid sparse requires spatial final sparse, middle stage divisible by 128 and 256 tokens, no ROI");
        let pool_start: usize = env
            .var("ANIMA_POOL_START")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        let pool_steps: usize = env
            .var("ANIMA_POOL_STEPS")
            .unwrap_or_else(|_| "3".into())
            .parse()?;
        let cache_enabled = env.var("ANIMA_NO_KV_CACHE").as_deref() != Ok("1");
        let bits = env
            .var("ANIMA_MLP_BITS")
            .unwrap_or_else(|_| "16".into())
            .parse::<u32>()?;
        ensure!(matches!(bits, 16 | 8 | 4), "MLP bits must be 16, 8 or 4");
        let sampler = match env.var("ANIMA_SAMPLER").as_deref().unwrap_or("euler") {
            "euler" => SamplerKind::Euler,
            "er_sde" => SamplerKind::ErSde,
            _ => bail!("invalid sampler"),
        };
        let block_chunk = env
            .var("ANIMA_BLOCK_CHUNK")
            .unwrap_or_else(|_| "2".into())
            .parse::<usize>()?;
        ensure!((1..=28).contains(&block_chunk), "block chunk must be 1..28");
        ensure!(
            pool_start <= 100 && pool_steps <= 100,
            "invalid pooling schedule"
        );
        Ok(Self {
            resolution: ResolutionPlan {
                low_steps,
                mid,
                ratio,
                low_ratio,
                low_num,
                low_den,
                mid_num,
                mid_den,
                first_a,
                first_b,
                last_a,
                last_b,
            },
            refine,
            refine_anchor,
            roi,
            rope_reference,
            rope_spectral,
            mlp_similarity,
            merge_blocks,
            mlp_compact,
            mlp_sort,
            mlp_energy,
            final_half_pv,
            budget,
            sparse_budget,
            full_sparse_steps,
            cohesion,
            spatial,
            edge_budget,
            mid_sparse,
            pool_start,
            pool_steps,
            cache_enabled,
            bits,
            sampler,
            block_chunk,
            profile_first,
            profile_final,
            profile_self,
        })
    }
}

pub(crate) fn validate_dimensions(width: usize, height: usize, steps: usize) -> Result<()> {
    ensure!(
        width >= 16
            && height >= 16
            && width % 16 == 0
            && height % 16 == 0
            && valid_image_extent(width, height)
            && (1..=100).contains(&steps),
        "invalid size or steps"
    );
    Ok(())
}

/// CPU-only inspection of the same grid and sampler schedule used in denoise.
pub(crate) fn plan(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 3,
        "usage: anima-metal plan WIDTH HEIGHT STEPS [DiT OPTIONS]"
    );
    let (width, height, steps) = (
        args[0].parse::<usize>()?,
        args[1].parse::<usize>()?,
        args[2].parse::<usize>()?,
    );
    let c = DenoiseOptions::from_env(width, height, steps, false, false)?;
    let sigmas = c
        .sampler
        .schedule(steps, c.refine.as_ref().map(|r| r.strength));
    let rows: Vec<_> = (0..steps).map(|i| {
        let (h,w) = c.resolution.grid(height/8,width/8,i);
        let transition = c.resolution.transition(i);
        let (sigma, name) = match transition {
            None => (sigmas[i],None),
            Some(GridTransition::Double) => (2.*sigmas[i]*(1./(1.+sigmas[i])),Some("double")),
            Some(GridTransition::Dct{a,b}) => (lift_matrices(a,b,sigmas[i])[129],Some("dct")),
        };
        let sparse_budget = if i >= steps-c.full_sparse_steps {c.sparse_budget} else if c.resolution.mid && i==c.resolution.low_steps {c.mid_sparse} else {0.};
        json!({"step":i+1,"width":w*8,"height":h*8,"tokens":h*w/4,"sigma":sigma,"next_sigma":sigmas[i+1],"transition":name,"sparse_budget":sparse_budget})
    }).collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "mode":"denoise-plan","width":width,"height":height,"steps":steps,
            "sampler":c.sampler.as_str(),"mlp_bits":c.bits,"block_chunk":c.block_chunk,
            "rope_reference":c.rope_reference,"rope_spectral":c.rope_spectral,
            "refinement":c.refine.as_ref().map(|r|json!({"source_width":r.width,"source_height":r.height,"strength":r.strength})),
            "trace":rows,"validation":"schedule and DiT configuration; model files, device and VAE constraints are checked during generation"
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn env(pairs: &[(&str, &str)]) -> Environment {
        Environment(
            pairs
                .iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v)))
                .collect(),
        )
    }
    #[test]
    fn fixed_4k_is_full_grid_for_every_step() -> Result<()> {
        let c = DenoiseOptions::parse(&Environment::default(), 3072, 4096, 8, false, false)?;
        assert_eq!(c.sampler, SamplerKind::Euler);
        assert_eq!(c.bits, 16);
        assert_eq!(c.block_chunk, 2);
        assert!(c.refine.is_none());
        assert_eq!(c.rope_reference, 0);
        for i in 0..8 {
            assert_eq!(c.resolution.grid(512, 384, i), (512, 384));
            assert_eq!(c.resolution.transition(i), None);
        }
        Ok(())
    }
    #[test]
    fn progressive_grid_and_transition_are_consistent() -> Result<()> {
        let e = env(&[
            ("ANIMA_PROGRESSIVE_LOW_STEPS", "2"),
            ("ANIMA_PROGRESSIVE_MID", "1"),
            ("ANIMA_PROGRESSIVE_LOW_RATIO", "3/8"),
            ("ANIMA_PROGRESSIVE_MID_RATIO", "5/8"),
        ]);
        let c = DenoiseOptions::parse(&e, 3072, 4096, 4, false, false)?;
        let r = c.resolution;
        assert_eq!(
            (0..4).map(|i| r.grid(512, 384, i)).collect::<Vec<_>>(),
            vec![(192, 144), (192, 144), (320, 240), (512, 384)]
        );
        assert_eq!(r.transition(1), None);
        assert_eq!(r.transition(2), Some(GridTransition::Dct { a: 3, b: 5 }));
        assert_eq!(r.transition(3), Some(GridTransition::Dct { a: 5, b: 8 }));
        let c = DenoiseOptions::parse(
            &env(&[("ANIMA_PROGRESSIVE_LOW_STEPS", "1")]),
            1024,
            1024,
            4,
            false,
            false,
        )?;
        assert_eq!(c.resolution.transition(1), Some(GridTransition::Double));
        Ok(())
    }
    #[test]
    fn rejects_invalid_settings_before_gpu() {
        for pairs in [
            vec![("ANIMA_ROPE_SPECTRAL", "1")],
            vec![("ANIMA_SAMPLER", "unknown")],
            vec![("ANIMA_FINAL_SPARSE_BUDGET", "NaN")],
            vec![("ANIMA_FULL_SPARSE_STEPS", "9")],
            vec![("ANIMA_FULL_SPARSE_STEPS", "2")],
            vec![("ANIMA_PROFILE_SELF", "1")],
            vec![("ANIMA_REFINE_ANCHOR", "0.5")],
            vec![("ANIMA_PROGRESSIVE_LOW_STEPS", "8")],
            vec![("ANIMA_MLP_BITS", "3")],
            vec![("ANIMA_FINAL_ROI", "0,0,0,1")],
            vec![("ANIMA_REFINE_SOURCE", "512x512")],
        ] {
            assert!(
                DenoiseOptions::parse(&env(&pairs), 3072, 4096, 8, false, false).is_err(),
                "{pairs:?}"
            );
        }
        assert!(
            DenoiseOptions::parse(&Environment::default(), 4096, 8192, 8, false, false).is_err()
        );
        assert!(
            DenoiseOptions::parse(&Environment::default(), 1024, 1024, 0, false, false).is_err()
        );
        assert!(DenoiseOptions::parse(&Environment::default(), 1024, 1024, 8, true, true).is_err());
    }
    #[test]
    fn backend_preflight_rejects_conflicting_attention_modes() -> Result<()> {
        let e = env(&[("ANIMA_ATTENTION_HEAD_CHUNK", "2")]);
        let c = DenoiseOptions::parse(&e, 3072, 4096, 8, false, false)?;
        assert!(c
            .validate_backend(&BackendOptions::parse(&e)?, 3072, 4096)
            .is_err());
        let e = env(&[
            ("ANIMA_DIRECT_ATTN", "1"),
            ("ANIMA_WIDE_ATTN", "1"),
            ("ANIMA_ATTN_GROUP8", "1"),
            ("ANIMA_DIRECT_V", "1"),
            ("ANIMA_FINAL_SPARSE_BUDGET", "0.08"),
            ("ANIMA_FINAL_SPARSE_EDGE_BUDGET", "0.02"),
            ("ANIMA_FINAL_SPARSE_SPATIAL", "1"),
            ("ANIMA_FULL_SPARSE_STEPS", "4"),
            ("ANIMA_FINAL_HYBRID_EVERY", "1"),
        ]);
        let c = DenoiseOptions::parse(&e, 3072, 4096, 4, false, false)?;
        c.validate_backend(&BackendOptions::parse(&e)?, 3072, 4096)?;
        assert!(c
            .validate_backend(&BackendOptions::parse(&e)?, 1152, 1536)
            .is_err());
        let e = env(&[("ANIMA_MLP_ROWS", "65")]);
        assert!(BackendOptions::parse(&e).is_err());
        Ok(())
    }
    #[test]
    fn refinement_validation_does_not_read_source_file() -> Result<()> {
        let e = env(&[
            ("ANIMA_REFINE_LATENT", "not-opened.f32"),
            ("ANIMA_REFINE_SOURCE", "1536x2048"),
            ("ANIMA_REFINE_STRENGTH", "0.12"),
            ("ANIMA_REFINE_ANCHOR", "0.35"),
        ]);
        let c = DenoiseOptions::parse(&e, 3072, 4096, 1, false, false)?;
        assert_eq!(c.refine.as_ref().unwrap().strength, 0.12);
        assert!(DenoiseOptions::parse(&e, 3072, 4096, 1, true, false).is_err());
        assert!(DenoiseOptions::parse(&e, 3072, 4096, 1, false, true).is_err());
        Ok(())
    }
}

impl DenoiseOptions {
    pub(crate) fn validate_backend(
        &self,
        g: &BackendOptions,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let m = width / 16 * (height / 16);
        let low_steps = self.resolution.low_steps;
        let Self {
            mlp_energy,
            mlp_sort,
            roi,
            bits,
            final_half_pv,
            budget,
            sparse_budget,
            mlp_similarity,
            spatial,
            edge_budget,
            pool_steps,
            pool_start,
            ..
        } = self;
        let mlp_energy = *mlp_energy;
        let mlp_sort = *mlp_sort;
        let roi = *roi;
        let bits = *bits;
        let final_half_pv = *final_half_pv;
        let budget = *budget;
        let sparse_budget = *sparse_budget;
        let mlp_similarity = *mlp_similarity;
        let spatial = *spatial;
        let edge_budget = *edge_budget;
        let pool_steps = *pool_steps;
        let pool_start = *pool_start;
        let wide_fp32 =
            g.direct_attention && g.wide_attention && g.attention_groups == 8 && !g.half_pv;
        ensure!(
            matches!(g.qkv_tile, 0 | 32 | 64 | 128),
            "QKV tile must be 0,32,64,128"
        );
        ensure!(
            (mlp_energy == 0. && !mlp_sort)
                || (roi.is_none() && g.fuse_residual && g.fuse_gelu && bits == 16),
            "MLP activation energy requires dense fused MLP, no ROI"
        );
        ensure!(
            g.attention_head_chunk == 0 || (wide_fp32),
            "head chunk requires --preset=exact (wide direct attention)"
        );
        ensure!(
            roi.is_none() || (wide_fp32 && g.pool_every == 0 && g.attention_head_chunk == 0),
            "final ROI requires exact wide attention without pooling or head chunk"
        );
        ensure!(
            !final_half_pv
                || (wide_fp32 && g.pool_every == 0 && g.attention_head_chunk == 0 && roi.is_none()),
            "final half PV needs exact wide path, no pooling/head chunk/ROI"
        );
        ensure!(
            budget == 0.
                || (!final_half_pv
                    && wide_fp32
                    && g.pool_every == 0
                    && g.attention_head_chunk == 0
                    && roi.is_none()),
            "final PV budget requires exact wide attention without pooling/head chunk/ROI/half PV"
        );
        ensure!(sparse_budget==0.||(!final_half_pv&&budget==0.&&wide_fp32&&g.pool_every==0&&g.attention_head_chunk==0&&(roi.is_none()||mlp_similarity.is_some())&&m%256==0&&m<=65536),"final sparse requires exact wide attention, token count divisible by 256 <=65536, no PV/pooling/head chunk/full-region merge");
        ensure!(
            !spatial || (sparse_budget > 0. && height % 128 == 0 && width % 128 == 0 && g.direct_v),
            "spatial sparse requires positive budget, direct V and dimensions divisible by 128"
        );
        ensure!(
            g.pool_every <= 28 && pool_steps <= 100 && pool_start <= 100 && g.pool_local <= 128,
            "invalid pooling schedule"
        );
        ensure!(
            low_steps == 0 || g.pool_every == 0,
            "progressive cannot combine with pooling"
        );
        ensure!(
            g.final_hybrid_every <= 20 && g.final_hybrid_radius <= 4,
            "invalid final hybrid schedule"
        );
        ensure!(g.final_hybrid_every==0 || (g.pool_every==0 && sparse_budget>0. && edge_budget>0. && roi.is_none() && width%1024==0 && height%64==0 && !g.half_pv && !final_half_pv),"final hybrid requires positive sparse/edge budget, width multiple 1024, height multiple 64, no ROI or old pooling");
        if g.pool_every > 0 {
            ensure!(
            width % 32 == 0
                && height % 32 == 0
                && wide_fp32
                && g.attention_head_chunk == 0,
            "pool requires wide direct FP32 attention, no head chunk, dimensions multiple of 32"
        );
        }
        Ok(())
    }
}
