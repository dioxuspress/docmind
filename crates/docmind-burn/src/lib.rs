//! Isolated `burn 0.22.1` (`Flex` pure-Rust SIMD backend) inference engine for `docmind`.
//!
//! Zero `candle` and zero `tokio` dependencies (enforced by CI `cargo tree` gate).

use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData, activation};
use docmind_core::{BridgeConfig, DocMindError, ForwardOutputs, Result, flatten_2d};
use safetensors::tensor::{Dtype as SafeDtype, SafeTensors};

pub struct BurnDocMindEngine {
  device: BurnDevice,
  num_grades: usize,
  rms1_w: BurnTensor<2>,
  // PyTorch/SafeTensors stores linear weights as [out, in]; Burn matmul expects [in, out].
  base_proj_wt: BurnTensor<2>,
  lora_a_wt: BurnTensor<2>,
  lora_b_wt: BurnTensor<2>,
  merged_proj_wt: BurnTensor<2>,
  down_proj_wt: BurnTensor<2>,
  rms2_w: BurnTensor<2>,
  jev_head_wt: BurnTensor<2>,
  grades_row: BurnTensor<2>,
  lora_scale: f32,
  rms_eps: f32,
  temperature: f32,
}

fn load_burn_tensor_2d(
  st: &SafeTensors<'_>,
  name: &str,
  expected: [usize; 2],
  device: &BurnDevice,
) -> Result<BurnTensor<2>> {
  let view = st.tensor(name)?;
  if view.dtype() != SafeDtype::F32 {
    return Err(DocMindError::Safetensors(format!(
      "tensor {name} is not F32"
    )));
  }
  let raw = view.data();
  let (chunks, rem) = raw.as_chunks::<4>();
  if !rem.is_empty() {
    return Err(DocMindError::Safetensors(format!(
      "tensor {name} not aligned to 4 bytes"
    )));
  }
  let mut floats = Vec::with_capacity(chunks.len());
  for &arr in chunks {
    floats.push(f32::from_le_bytes(arr));
  }
  if floats.len() != expected[0] * expected[1] {
    return Err(DocMindError::Safetensors(format!(
      "shape mismatch on {name}"
    )));
  }
  Ok(BurnTensor::<2>::from_data(
    TensorData::new(floats, expected),
    device,
  ))
}

impl BurnDocMindEngine {
  pub fn from_safetensors_bytes(st_bytes: &[u8], cfg: &BridgeConfig) -> Result<Self> {
    let device = BurnDevice::flex();
    let st = SafeTensors::deserialize(st_bytes)?;

    let rms1_w = load_burn_tensor_2d(&st, "rms1.weight", [1, cfg.d_model], &device)?;
    let base_w = load_burn_tensor_2d(&st, "base_proj.weight", [cfg.d_ff, cfg.d_model], &device)?;
    let lora_a_w = load_burn_tensor_2d(&st, "lora_a.weight", [cfg.lora_r, cfg.d_model], &device)?;
    let lora_b_w = load_burn_tensor_2d(&st, "lora_b.weight", [cfg.d_ff, cfg.lora_r], &device)?;
    let down_w = load_burn_tensor_2d(&st, "down_proj.weight", [cfg.d_model, cfg.d_ff], &device)?;
    let rms2_w = load_burn_tensor_2d(&st, "rms2.weight", [1, cfg.d_model], &device)?;
    let jev_w = load_burn_tensor_2d(
      &st,
      "jev_head.weight",
      [cfg.num_grades, cfg.d_model],
      &device,
    )?;

    let grades: Vec<f32> = (0..cfg.num_grades).map(|g| g as f32).collect();
    let grades_row =
      BurnTensor::<2>::from_data(TensorData::new(grades, [1, cfg.num_grades]), &device);

    let lora_scale = cfg.lora_alpha / (cfg.lora_r as f32);
    let base_proj_wt = base_w.transpose();
    let lora_a_wt = lora_a_w.transpose();
    let lora_b_wt = lora_b_w.transpose();
    let merged_proj_wt = base_proj_wt.clone()
      + lora_a_wt
        .clone()
        .matmul(lora_b_wt.clone())
        .mul_scalar(lora_scale);

    Ok(Self {
      device,
      num_grades: cfg.num_grades,
      rms1_w,
      base_proj_wt,
      lora_a_wt,
      lora_b_wt,
      merged_proj_wt,
      down_proj_wt: down_w.transpose(),
      rms2_w,
      jev_head_wt: jev_w.transpose(),
      grades_row,
      lora_scale,
      rms_eps: cfg.rms_eps as f32,
      temperature: cfg.calibrated_temperature,
    })
  }

  fn rms_norm(&self, x: BurnTensor<2>, w_row: BurnTensor<2>) -> BurnTensor<2> {
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(1);
    let inv_rms = (mean_sq + self.rms_eps).sqrt().recip();
    x * inv_rms * w_row
  }

  pub fn forward_tensor(
    &self,
    x: BurnTensor<2>,
    use_merged_lora: bool,
  ) -> (BurnTensor<2>, BurnTensor<2>, BurnTensor<2>, BurnTensor<2>) {
    let h1 = self.rms_norm(x.clone(), self.rms1_w.clone());
    let proj = if use_merged_lora {
      h1.matmul(self.merged_proj_wt.clone())
    } else {
      let base_out = h1.clone().matmul(self.base_proj_wt.clone());
      let lora_out = h1
        .matmul(self.lora_a_wt.clone())
        .matmul(self.lora_b_wt.clone())
        .mul_scalar(self.lora_scale);
      base_out + lora_out
    };
    let up = activation::silu(proj);
    let residual = x + up.matmul(self.down_proj_wt.clone());
    let h2 = self.rms_norm(residual, self.rms2_w.clone());

    let l2_denom = (h2.clone().powf_scalar(2.0).sum_dim(1) + 1e-12_f32).sqrt();
    let emb = h2.clone() / l2_denom;

    let raw_logits = h2.matmul(self.jev_head_wt.clone());
    let probs = activation::softmax(raw_logits.clone().div_scalar(self.temperature), 1);
    let jev_score = (probs.clone() * self.grades_row.clone()).sum_dim(1);
    (emb, raw_logits, probs, jev_score)
  }

  pub fn forward_batch(
    &self,
    inputs: &[Vec<f32>],
    use_merged_lora: bool,
  ) -> Result<ForwardOutputs> {
    let (batch, cols, flat) = flatten_2d(inputs)?;
    let x = BurnTensor::<2>::from_data(TensorData::new(flat, [batch, cols]), &self.device);
    let (emb, logits, probs, scores) = self.forward_tensor(x, use_merged_lora);

    let emb_vec = emb
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("burn emb extract error: {e:?}")))?;
    let log_vec = logits
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("burn logits extract error: {e:?}")))?;
    let prb_vec = probs
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("burn probs extract error: {e:?}")))?;
    let scr_vec = scores
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("burn jev extract error: {e:?}")))?;

    Ok(ForwardOutputs {
      embeddings: emb_vec.chunks_exact(cols).map(|c| c.to_vec()).collect(),
      raw_logits: log_vec
        .chunks_exact(self.num_grades)
        .map(|c| c.to_vec())
        .collect(),
      calibrated_probs: prb_vec
        .chunks_exact(self.num_grades)
        .map(|c| c.to_vec())
        .collect(),
      jev_scores: scr_vec,
    })
  }

  pub fn make_input_tensor(&self, inputs: &[Vec<f32>]) -> Result<BurnTensor<2>> {
    let (batch, cols, flat) = flatten_2d(inputs)?;
    Ok(BurnTensor::<2>::from_data(
      TensorData::new(flat, [batch, cols]),
      &self.device,
    ))
  }

  /// Reverse red-gate probe: demonstrates the silent drift when someone forgets `lora_alpha / r`
  /// scaling (`scale = 1.0` instead of `2.0`) or loads a square `[d, d]` PyTorch weight without `.transpose()`.
  pub fn probe_square_transpose_and_lora_scale_traps(
    &self,
    inputs: &[Vec<f32>],
  ) -> Result<(f32, f32)> {
    let (batch, cols, flat) = flatten_2d(inputs)?;
    let x = BurnTensor::<2>::from_data(TensorData::new(flat, [batch, cols]), &self.device);

    // 1. Missing lora_alpha/r scale (1.0 instead of 2.0)
    let h1 = self.rms_norm(x.clone(), self.rms1_w.clone());
    let wrong_proj = h1.clone().matmul(self.base_proj_wt.clone())
      + h1
        .matmul(self.lora_a_wt.clone())
        .matmul(self.lora_b_wt.clone());
    let wrong_res = x.clone() + activation::silu(wrong_proj).matmul(self.down_proj_wt.clone());
    let wrong_h2 = self.rms_norm(wrong_res, self.rms2_w.clone());
    let wrong_logits = wrong_h2.matmul(self.jev_head_wt.clone());
    let (_, true_logits, _, _) = self.forward_tensor(x.clone(), false);

    let wrong_v = wrong_logits
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("{e:?}")))?;
    let true_v = true_logits
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("{e:?}")))?;
    let scale_drift = wrong_v
      .iter()
      .zip(true_v.iter())
      .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));

    // 2. Square [d_model, d_model] linear weight loaded from PyTorch [out, in] without `.transpose()`
    let square_pt_w = self
      .down_proj_wt
      .clone()
      .transpose()
      .matmul(self.base_proj_wt.clone().transpose());
    let correct_sq = x.clone().matmul(square_pt_w.clone().transpose());
    let untransposed_sq = x.matmul(square_pt_w);
    let c_v = correct_sq
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("{e:?}")))?;
    let u_v = untransposed_sq
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| DocMindError::Validation(format!("{e:?}")))?;
    let transpose_drift = c_v
      .iter()
      .zip(u_v.iter())
      .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));

    Ok((scale_drift, transpose_drift))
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
  fn burn_flex_matches_l4_pytorch_golden_and_catches_transpose_and_scale_traps() -> Result<()> {
    let (fixture, _) = load_bridge_fixture_verified(&default_fixture_path())?;
    let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let engine = BurnDocMindEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

    let unmerged = engine.forward_batch(&fixture.test_inputs, false)?;
    let merged = engine.forward_batch(&fixture.test_inputs, true)?;
    let parity = compute_parity(&unmerged, &fixture.pytorch_golden_outputs)?;
    assert_parity_under_threshold("Burn-0.22-Flex", &parity, 1.0e-5)?;

    let merge_diff = max_abs_diff_2d(&unmerged.raw_logits, &merged.raw_logits)?;
    assert!(
      merge_diff < 1.0e-5,
      "burn merged vs unmerged diff too high: {merge_diff:.3e}"
    );

    let (scale_drift, transpose_drift) =
      engine.probe_square_transpose_and_lora_scale_traps(&fixture.test_inputs)?;
    assert!(
      scale_drift > 0.1,
      "reverse red gate: omitting lora_alpha/r should drift logits (got {scale_drift:.3e})"
    );
    assert!(
      transpose_drift > 0.1,
      "reverse red gate: untransposed square weight should drift silently (got {transpose_drift:.3e})"
    );
    Ok(())
  }
}
