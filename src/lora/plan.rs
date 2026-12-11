//! CPU-only checkpoint alias indexing and adapter preflight.
use super::*;
use std::collections::HashSet;

pub(super) struct TensorSpan {
    range: std::ops::Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
}
impl TensorSpan {
    fn new(t: &TensorView<'_>, raw: &[u8]) -> Result<Self> {
        let start = (t.data().as_ptr() as usize)
            .checked_sub(raw.as_ptr() as usize)
            .context("adapter span starts before file")?;
        let end = start
            .checked_add(t.data().len())
            .context("adapter span overflow")?;
        ensure!(end <= raw.len(), "adapter span exceeds file");
        Ok(Self {
            range: start..end,
            dtype: t.dtype(),
            shape: t.shape().to_vec(),
        })
    }
    pub(super) fn view<'a>(&self, raw: &'a [u8]) -> Result<TensorView<'a>> {
        Ok(TensorView::new(
            self.dtype,
            self.shape.clone(),
            raw.get(self.range.clone())
                .context("adapter span exceeds file")?,
        )?)
    }
}
pub(super) struct Target {
    pub(super) down: TensorSpan,
    pub(super) up: TensorSpan,
    pub(super) factor: f32,
}

pub(super) fn checkpoint_aliases(base: &SafeTensors) -> Result<HashMap<String, String>> {
    let mut allowed = HashMap::new();
    let mut insert = |alias: String, key: String| -> Result<()> {
        if let Some(previous) = allowed.insert(alias.clone(), key.clone()) {
            ensure!(
                previous == key,
                "ambiguous LoRA alias {alias}: {previous} vs {key}"
            );
        }
        Ok(())
    };
    for (key, t) in base.tensors() {
        if let Some(k) = key
            .strip_prefix("model.diffusion_model.")
            .or_else(|| key.strip_prefix("net."))
        {
            if (k.starts_with("blocks.")
                || k.starts_with("llm_adapter.blocks.")
                || k == "llm_adapter.out_proj.weight")
                && k.ends_with(".weight")
                && t.shape().len() == 2
            {
                let k = k.strip_suffix(".weight").unwrap();
                insert(format!("lora_unet_{}", k.replace('.', "_")), key.clone())?;
                insert(k.to_string(), key)?;
            }
        }
    }
    Ok(allowed)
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
        Dtype::I32 => i32::from_le_bytes(t.data().try_into()?) as f32,
        Dtype::I64 => i64::from_le_bytes(t.data().try_into()?) as f32,
        _ => bail!("unsupported alpha dtype"),
    })
}

pub(super) fn plan_targets(
    base: &SafeTensors,
    st: &SafeTensors,
    raw: &[u8],
    allowed: &HashMap<String, String>,
    scale: f32,
) -> Result<HashMap<String, Target>> {
    let mut targets = HashMap::new();
    let mut used = HashSet::new();
    let names = st.names().into_iter().collect::<HashSet<_>>();
    for name in st.names() {
        let Some((stem, up_suffix)) = [
            (".lora_down.weight", ".lora_up.weight"),
            (".lora_A.weight", ".lora_B.weight"),
            (".lora_A.default.weight", ".lora_B.default.weight"),
            (".lora_A", ".lora_B"),
        ]
        .into_iter()
        .find_map(|(d, u)| name.strip_suffix(d).map(|s| (s, u))) else {
            continue;
        };
        let normalized = stem.strip_prefix("base_model.model.").unwrap_or(stem);
        let normalized = normalized
            .strip_prefix("model.diffusion_model.")
            .or_else(|| normalized.strip_prefix("diffusion_model."))
            .or_else(|| normalized.strip_prefix("net."))
            .unwrap_or(normalized);
        let key = allowed
            .get(normalized)
            .with_context(|| format!("unsupported LoRA target {stem}"))?;
        let w = base.tensor(key)?;
        ensure!(
            w.dtype() == Dtype::BF16,
            "LoRA requires BF16 base target {key}"
        );
        let down = st.tensor(name)?;
        let up_name = format!("{stem}{up_suffix}");
        let up = st.tensor(&up_name)?;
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
            [&down, &up]
                .iter()
                .all(|t| matches!(t.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32)),
            "unsupported LoRA dtype"
        );
        let alpha_name = format!("{stem}.alpha");
        let alpha = if names.contains(alpha_name.as_str()) {
            used.insert(alpha_name.clone());
            scalar(&st.tensor(&alpha_name)?)?
        } else {
            rank as f32
        };
        let factor = scale * alpha / rank as f32;
        ensure!(factor.is_finite(), "nonfinite LoRA factor");
        used.insert(name.to_string());
        used.insert(up_name.clone());
        ensure!(
            targets
                .insert(
                    key.clone(),
                    Target {
                        down: TensorSpan::new(&down, raw)?,
                        up: TensorSpan::new(&up, raw)?,
                        factor
                    }
                )
                .is_none(),
            "duplicate LoRA target {key}"
        );
    }
    ensure!(
        !targets.is_empty() && used.len() == names.len(),
        "unsupported or orphan LoRA tensors: {} of {}",
        names.len().saturating_sub(used.len()),
        names.len()
    );
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize, TensorView};
    #[test]
    fn peft_and_kohya_mapping_integer_alpha_and_orphans() -> Result<()> {
        let raw = [0u8; 8];
        let base = serialize(
            [(
                "net.blocks.0.self_attn.q_proj.weight",
                TensorView::new(Dtype::BF16, vec![2, 2], &raw)?,
            )],
            None,
        )?;
        let base = SafeTensors::deserialize(&base)?;
        let aliases = checkpoint_aliases(&base)?;
        let alpha = 2i32.to_le_bytes();
        let stem = "base_model.model.net.blocks.0.self_attn.q_proj";
        let down = format!("{stem}.lora_A.default.weight");
        let up = format!("{stem}.lora_B.default.weight");
        let an = format!("{stem}.alpha");
        let entries = || -> Result<Vec<(String, TensorView)>> {
            Ok(vec![
                (down.clone(), TensorView::new(Dtype::F32, vec![1, 2], &raw)?),
                (up.clone(), TensorView::new(Dtype::F32, vec![2, 1], &raw)?),
                (an.clone(), TensorView::new(Dtype::I32, vec![], &alpha)?),
            ])
        };
        let data = serialize(entries()?, None)?;
        let st = SafeTensors::deserialize(&data)?;
        let plans = plan_targets(&base, &st, &data, &aliases, 0.5)?;
        let plan = plans.values().next().unwrap();
        assert_eq!(plan.factor, 1.);
        assert_eq!(plan.down.view(&data)?.data(), st.tensor(&down)?.data());
        assert_eq!(plan.up.view(&data)?.data(), st.tensor(&up)?.data());
        assert!(plan.up.view(&[]).is_err());
        let mut orphan = entries()?;
        orphan.push((
            "unknown.alpha".into(),
            TensorView::new(Dtype::I32, vec![], &alpha)?,
        ));
        let data = serialize(orphan, None)?;
        assert!(plan_targets(
            &base,
            &SafeTensors::deserialize(&data)?,
            &data,
            &aliases,
            0.5
        )
        .is_err());
        Ok(())
    }
    #[test]
    fn ambiguous_aliases_rejected() -> Result<()> {
        let raw = [0u8; 2];
        let v = || TensorView::new(Dtype::BF16, vec![1, 1], &raw);
        let data = serialize(
            [
                ("net.blocks.0.a.weight", v()?),
                ("model.diffusion_model.blocks.0.a.weight", v()?),
            ],
            None,
        )?;
        assert!(checkpoint_aliases(&SafeTensors::deserialize(&data)?).is_err());
        Ok(())
    }
}
