//! Isolated Hugging Face `candle 0.11.0` inference engine for `docmind`.
//!
//! Zero `burn` and zero `tokio` dependencies (enforced by CI `cargo tree` gate).

use std::collections::BTreeMap;

use candle_core::{D, DType, Device as CandleDevice, Module, Tensor as CandleTensor};
use candle_nn::{Linear as CandleLinear, VarBuilder, ops as candle_ops};
use docmind_core::{BridgeConfig, DocMindError, ForwardOutputs, Result, flatten_2d};

#[derive(Clone)]
pub struct NamedLoraAdapter {
  lora_a: CandleLinear,
  lora_b: CandleLinear,
  scale: f64,
}

pub struct CandleDocMindEngine {
  rms1_w: CandleTensor,
  base_proj: CandleLinear,
  lora_a: CandleLinear,
  lora_b: CandleLinear,
  merged_proj: CandleLinear,
  down_proj: CandleLinear,
  rms2_w: CandleTensor,
  jev_head: CandleLinear,
  lora_scale: f64,
  rms_eps: f64,
  temperature: f64,
  adapters: BTreeMap<String, NamedLoraAdapter>,
}

fn map_candle_err(err: candle_core::Error) -> DocMindError {
  DocMindError::Validation(format!("candle error: {err}"))
}

impl CandleDocMindEngine {
  /// Loads the 7 F32 SafeTensors weights directly from memory and pre-computes the merged LoRA weight.
  pub fn from_safetensors_bytes(st_bytes: &[u8], cfg: &BridgeConfig) -> Result<Self> {
    let dev = CandleDevice::Cpu;
    let vb =
      VarBuilder::from_slice_safetensors(st_bytes, DType::F32, &dev).map_err(map_candle_err)?;

    let rms1_w = vb.get(cfg.d_model, "rms1.weight").map_err(map_candle_err)?;
    let base_w = vb
      .get((cfg.d_ff, cfg.d_model), "base_proj.weight")
      .map_err(map_candle_err)?;
    let lora_a_w = vb
      .get((cfg.lora_r, cfg.d_model), "lora_a.weight")
      .map_err(map_candle_err)?;
    let lora_b_w = vb
      .get((cfg.d_ff, cfg.lora_r), "lora_b.weight")
      .map_err(map_candle_err)?;
    let down_w = vb
      .get((cfg.d_model, cfg.d_ff), "down_proj.weight")
      .map_err(map_candle_err)?;
    let rms2_w = vb.get(cfg.d_model, "rms2.weight").map_err(map_candle_err)?;
    let jev_w = vb
      .get((cfg.num_grades, cfg.d_model), "jev_head.weight")
      .map_err(map_candle_err)?;

    let scale = f64::from(cfg.lora_alpha / (cfg.lora_r as f32));
    let delta_w =
      (lora_b_w.matmul(&lora_a_w).map_err(map_candle_err)? * scale).map_err(map_candle_err)?;
    let merged_w = (&base_w + &delta_w).map_err(map_candle_err)?;

    let mut adapters = BTreeMap::new();
    adapters.insert(
      "default".to_string(),
      NamedLoraAdapter {
        lora_a: CandleLinear::new(lora_a_w.clone(), None),
        lora_b: CandleLinear::new(lora_b_w.clone(), None),
        scale,
      },
    );
    // Register a zero-scale base-only reference adapter for ablation & multi-tenant routing checks.
    adapters.insert(
      "base_only".to_string(),
      NamedLoraAdapter {
        lora_a: CandleLinear::new(lora_a_w.clone(), None),
        lora_b: CandleLinear::new(lora_b_w.clone(), None),
        scale: 0.0,
      },
    );

    Ok(Self {
      rms1_w,
      base_proj: CandleLinear::new(base_w, None),
      lora_a: CandleLinear::new(lora_a_w, None),
      lora_b: CandleLinear::new(lora_b_w, None),
      merged_proj: CandleLinear::new(merged_w, None),
      down_proj: CandleLinear::new(down_w, None),
      rms2_w,
      jev_head: CandleLinear::new(jev_w, None),
      lora_scale: scale,
      rms_eps: cfg.rms_eps,
      temperature: f64::from(cfg.calibrated_temperature),
      adapters,
    })
  }

  /// Registers an additional Multi-LoRA adapter sharing the singleton base backbone weights.
  pub fn register_scaled_adapter(&mut self, name: impl Into<String>, scale_multiplier: f64) {
    self.adapters.insert(
      name.into(),
      NamedLoraAdapter {
        lora_a: self.lora_a.clone(),
        lora_b: self.lora_b.clone(),
        scale: self.lora_scale * scale_multiplier,
      },
    );
  }

  fn rms_norm(&self, x: &CandleTensor, w: &CandleTensor) -> candle_core::Result<CandleTensor> {
    let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + self.rms_eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv_rms)?.broadcast_mul(w)
  }

  fn forward_with_proj(
    &self,
    x: &CandleTensor,
    proj: CandleTensor,
  ) -> candle_core::Result<(CandleTensor, CandleTensor, CandleTensor, CandleTensor)> {
    let up = candle_ops::silu(&proj)?;
    let residual = (x + self.down_proj.forward(&up)?)?;
    let h2 = self.rms_norm(&residual, &self.rms2_w)?;

    let norm_denom = (h2.sqr()?.sum_keepdim(D::Minus1)? + 1e-12)?.sqrt()?;
    let emb = h2.broadcast_div(&norm_denom)?;

    let raw_logits = self.jev_head.forward(&h2)?;
    let scaled_logits = (&raw_logits / self.temperature)?;
    let probs = candle_ops::softmax(&scaled_logits, D::Minus1)?;

    let n_grades = raw_logits.dim(D::Minus1)?;
    let grade_vals: Vec<f32> = (0..n_grades).map(|g| g as f32).collect();
    let grades_t = CandleTensor::from_vec(grade_vals, (1, n_grades), x.device())?;
    let jev_score = probs.broadcast_mul(&grades_t)?.sum(D::Minus1)?;
    Ok((emb, raw_logits, probs, jev_score))
  }

  /// Runs a tensor batch through either pre-merged LoRA (`use_merged_lora = true`)
  /// or dynamic unmerged LoRA bypass (`use_merged_lora = false`).
  pub fn forward_tensor(
    &self,
    x: &CandleTensor,
    use_merged_lora: bool,
  ) -> candle_core::Result<(CandleTensor, CandleTensor, CandleTensor, CandleTensor)> {
    let h1 = self.rms_norm(x, &self.rms1_w)?;
    let proj = if use_merged_lora {
      self.merged_proj.forward(&h1)?
    } else {
      let base_out = self.base_proj.forward(&h1)?;
      let low_rank = self.lora_b.forward(&self.lora_a.forward(&h1)?)?;
      (base_out + (low_rank * self.lora_scale)?)?
    };
    self.forward_with_proj(x, proj)
  }

  pub fn forward_batch(
    &self,
    inputs: &[Vec<f32>],
    use_merged_lora: bool,
  ) -> Result<ForwardOutputs> {
    let (batch, cols, flat) = flatten_2d(inputs)?;
    let x =
      CandleTensor::from_vec(flat, (batch, cols), &CandleDevice::Cpu).map_err(map_candle_err)?;
    let (emb, logits, probs, scores) = self
      .forward_tensor(&x, use_merged_lora)
      .map_err(map_candle_err)?;
    Ok(ForwardOutputs {
      embeddings: emb.to_vec2::<f32>().map_err(map_candle_err)?,
      raw_logits: logits.to_vec2::<f32>().map_err(map_candle_err)?,
      calibrated_probs: probs.to_vec2::<f32>().map_err(map_candle_err)?,
      jev_scores: scores.to_vec1::<f32>().map_err(map_candle_err)?,
    })
  }

  /// Runs a batch on a named Multi-LoRA adapter without duplicating base backbone weights.
  pub fn forward_batch_with_adapter(
    &self,
    inputs: &[Vec<f32>],
    adapter_name: &str,
  ) -> Result<ForwardOutputs> {
    let adapter = self
      .adapters
      .get(adapter_name)
      .ok_or_else(|| DocMindError::Validation(format!("unknown LoRA adapter: {adapter_name}")))?;
    let (batch, cols, flat) = flatten_2d(inputs)?;
    let x =
      CandleTensor::from_vec(flat, (batch, cols), &CandleDevice::Cpu).map_err(map_candle_err)?;
    let h1 = self.rms_norm(&x, &self.rms1_w).map_err(map_candle_err)?;
    let base_out = self.base_proj.forward(&h1).map_err(map_candle_err)?;
    let low_rank = adapter
      .lora_b
      .forward(&adapter.lora_a.forward(&h1).map_err(map_candle_err)?)
      .map_err(map_candle_err)?;
    let proj =
      (base_out + (low_rank * adapter.scale).map_err(map_candle_err)?).map_err(map_candle_err)?;
    let (emb, logits, probs, scores) = self.forward_with_proj(&x, proj).map_err(map_candle_err)?;
    Ok(ForwardOutputs {
      embeddings: emb.to_vec2::<f32>().map_err(map_candle_err)?,
      raw_logits: logits.to_vec2::<f32>().map_err(map_candle_err)?,
      calibrated_probs: probs.to_vec2::<f32>().map_err(map_candle_err)?,
      jev_scores: scores.to_vec1::<f32>().map_err(map_candle_err)?,
    })
  }

  /// Reusable tensor constructor for tight microbenchmark loops.
  pub fn make_input_tensor(&self, inputs: &[Vec<f32>]) -> Result<CandleTensor> {
    let (batch, cols, flat) = flatten_2d(inputs)?;
    CandleTensor::from_vec(flat, (batch, cols), &CandleDevice::Cpu).map_err(map_candle_err)
  }
}

#[cfg(test)]
mod tests {
  use docmind_core::{
    assert_parity_under_threshold, compute_parity, default_fixture_path,
    load_bridge_fixture_verified, max_abs_diff_2d, pack_weights_to_safetensors_bytes,
  };

  use super::*;

  #[test]
  fn candle_matches_l4_pytorch_golden_and_detects_missing_lora_adapter() -> Result<()> {
    let (fixture, _) = load_bridge_fixture_verified(&default_fixture_path())?;
    let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let mut engine = CandleDocMindEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

    let unmerged = engine.forward_batch(&fixture.test_inputs, false)?;
    let merged = engine.forward_batch(&fixture.test_inputs, true)?;
    let parity = compute_parity(&unmerged, &fixture.pytorch_golden_outputs)?;
    assert_parity_under_threshold("Candle-0.11", &parity, 1.0e-5)?;

    let merge_diff = max_abs_diff_2d(&unmerged.raw_logits, &merged.raw_logits)?;
    assert!(
      merge_diff < 1.0e-5,
      "merged vs unmerged LoRA diff too high: {merge_diff:.3e}"
    );

    // Multi-LoRA hot-swap: default adapter matches unmerged exactly; base_only must diverge sharply!
    let via_default = engine.forward_batch_with_adapter(&fixture.test_inputs, "default")?;
    assert_eq!(
      max_abs_diff_2d(&unmerged.raw_logits, &via_default.raw_logits)?,
      0.0
    );

    let base_only = engine.forward_batch_with_adapter(&fixture.test_inputs, "base_only")?;
    let base_parity = compute_parity(&base_only, &fixture.pytorch_golden_outputs)?;
    assert!(
      base_parity.raw_logits_max_abs_err > 0.1,
      "reverse red gate failed: dropping LoRA should visibly degrade logits (got {:.3e})",
      base_parity.raw_logits_max_abs_err
    );

    engine.register_scaled_adapter("strict_audit", 1.0);
    let strict = engine.forward_batch_with_adapter(&fixture.test_inputs, "strict_audit")?;
    assert!(max_abs_diff_2d(&unmerged.raw_logits, &strict.raw_logits)? < 1e-6);
    Ok(())
  }
}
