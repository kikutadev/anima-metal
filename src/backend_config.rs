//! Immutable Metal kernel configuration, parsed before creating a device.
use super::*;

#[derive(Clone, Copy)]
pub(crate) struct NagSettings {
    pub(crate) scale: f32,
    pub(crate) tau: f32,
    pub(crate) alpha: f32,
    pub(crate) steps: usize,
}
impl NagSettings {
    pub(crate) fn from_env() -> Result<Self> {
        Self::parse(&Environment::capture())
    }
    pub(crate) fn parse(env: &Environment) -> Result<Self> {
        let get = |key, default: &str| env.var(key).unwrap_or_else(|_| default.into());
        let s = Self {
            scale: get("ANIMA_NAG_SCALE", "3").parse()?,
            tau: get("ANIMA_NAG_TAU", "2.5").parse()?,
            alpha: get("ANIMA_NAG_ALPHA", "0.5").parse()?,
            steps: get("ANIMA_NAG_STEPS", "100").parse()?,
        };
        ensure!(
            (0.0..=20.0).contains(&s.scale)
                && (1.0..=20.0).contains(&s.tau)
                && (0.0..=1.0).contains(&s.alpha)
                && s.steps <= 100,
            "invalid NAG parameters"
        );
        Ok(s)
    }
    pub(crate) fn active(self) -> bool {
        self.scale > 0. && self.alpha > 0. && self.steps > 0
    }
}

pub(crate) fn guidance(env: &Environment) -> Result<f32> {
    let cfg: f32 = env
        .var("ANIMA_CFG")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!(
        cfg.is_finite() && (1. ..=30.).contains(&cfg),
        "CFG must be 1..30"
    );
    Ok(cfg)
}
pub(crate) struct BackendOptions {
    pub(crate) final_hybrid_every: usize,
    pub(crate) final_hybrid_radius: usize,
    pub(crate) pool_every: usize,
    pub(crate) pool_local: usize,
    pub(crate) half_pv: bool,
    pub(crate) fuse_gelu: bool,
    pub(crate) fuse_residual: bool,
    pub(crate) direct_attention: bool,
    pub(crate) shape_quant: bool,
    pub(crate) quant_adaptive: bool,
    pub(crate) vae_queries: usize,
    pub(crate) vae_query_chunk: usize,
    pub(crate) attention_head_chunk: usize,
    pub(crate) vae_half_pv: bool,
    pub(crate) vae_shared_tile: bool,
    pub(crate) vae_packed_kv: bool,
    pub(crate) vae_reuse: bool,
    pub(crate) fast_vae: bool,
    pub(crate) reuse_encoder: bool,
    pub(crate) direct_v: bool,
    pub(crate) qkv_tile: usize,
    pub(crate) mlp_rows: usize,
    pub(crate) mlp_wide: bool,
    pub(crate) large_tiles: bool,
    pub(crate) profile_self: bool,
    pub(crate) wide_attention: bool,
    pub(crate) nag: NagSettings,
    pub(crate) attention_groups: usize,
    pub(crate) negative_context: bool,
    pub(crate) guidance: f32,
}
impl BackendOptions {
    pub(crate) fn from_env() -> Result<Self> {
        Self::parse(&Environment::capture())
    }
    pub(crate) fn parse(env: &Environment) -> Result<Self> {
        let vae_queries: usize = env
            .var("ANIMA_VAE_QUERIES")
            .unwrap_or_else(|_| "16".into())
            .parse()?;
        ensure!(
            matches!(vae_queries, 16 | 24 | 32 | 48 | 64),
            "VAE queries must be 16, 24, 32, 48 or 64"
        );
        let vae_query_chunk: usize = env
            .var("ANIMA_VAE_QUERY_CHUNK")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        ensure!(
            vae_query_chunk == 0
                || (vae_query_chunk >= 64 && vae_query_chunk <= 65536 && vae_query_chunk % 64 == 0),
            "VAE query chunk must be 0 or a multiple of 64 (64..65536)"
        );
        let attention_head_chunk: usize = env
            .var("ANIMA_ATTENTION_HEAD_CHUNK")
            .unwrap_or_else(|_| "0".into())
            .parse()?;
        ensure!(
            attention_head_chunk <= H,
            "attention head chunk must be 0..16"
        );
        let mlp_rows = env
            .var("ANIMA_MLP_ROWS")
            .unwrap_or_else(|_| "0".into())
            .parse::<usize>()?;
        ensure!(
            mlp_rows == 0 || (mlp_rows >= 64 && mlp_rows % 64 == 0 && mlp_rows <= 16384),
            "MLP rows must be 0 or a multiple of 64 (64–16384)"
        );
        Ok(Self {
            final_hybrid_every: env
                .var("ANIMA_FINAL_HYBRID_EVERY")
                .unwrap_or_else(|_| "0".into())
                .parse()?,
            final_hybrid_radius: env
                .var("ANIMA_FINAL_HYBRID_RADIUS")
                .unwrap_or_else(|_| "1".into())
                .parse()?,
            pool_every: env
                .var("ANIMA_POOL_EVERY")
                .unwrap_or_else(|_| "0".into())
                .parse()?,
            pool_local: env
                .var("ANIMA_POOL_LOCAL")
                .unwrap_or_else(|_| "0".into())
                .parse()?,
            half_pv: env.var("ANIMA_HALF_PV").as_deref() == Ok("1"),
            fuse_gelu: env.var("ANIMA_FUSED_GELU").as_deref() == Ok("1"),
            fuse_residual: env.var("ANIMA_FUSED_RESIDUAL").as_deref() == Ok("1"),
            direct_attention: env.var("ANIMA_DIRECT_ATTN").as_deref() == Ok("1"),
            shape_quant: env.var("ANIMA_SHAPE_QUANT").as_deref() == Ok("1"),
            quant_adaptive: env.var("ANIMA_QUANT_ADAPTIVE").as_deref() == Ok("1"),
            vae_queries: vae_queries,
            vae_query_chunk: vae_query_chunk,
            attention_head_chunk: attention_head_chunk,
            vae_half_pv: env.var("ANIMA_VAE_HALF_PV").as_deref() == Ok("1"),
            vae_shared_tile: env.var("ANIMA_VAE_SHARED_TILE").as_deref() == Ok("1"),
            vae_packed_kv: env.var("ANIMA_VAE_PACKED_KV").as_deref() == Ok("1"),
            vae_reuse: env.var("ANIMA_VAE_REUSE").as_deref() == Ok("1"),
            fast_vae: env.var("ANIMA_FAST_VAE").as_deref() == Ok("1"),
            reuse_encoder: env.var("ANIMA_REUSE_ENCODER").as_deref() == Ok("1"),
            direct_v: env.var("ANIMA_DIRECT_V").as_deref() == Ok("1"),
            qkv_tile: env
                .var("ANIMA_QKV_TILE")
                .unwrap_or_else(|_| "0".into())
                .parse()?,
            mlp_rows: mlp_rows,
            mlp_wide: env.var("ANIMA_MLP_WIDE").as_deref() == Ok("1"),
            large_tiles: env.var("ANIMA_LARGE_TILES").as_deref() == Ok("1"),
            profile_self: env.var("ANIMA_PROFILE_SELF").as_deref() == Ok("1"),
            wide_attention: env.var("ANIMA_WIDE_ATTN").as_deref() == Ok("1"),
            nag: NagSettings::parse(env)?,
            attention_groups: if env.var("ANIMA_ATTN_GROUP8").as_deref() == Ok("1") {
                8
            } else {
                4
            },
            negative_context: env.var_os("ANIMA_NEG_CONTEXT").is_some(),
            guidance: guidance(env)?,
        })
    }
}
