use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use safetensors::tensor::{Dtype as SafeDtype, TensorView};
use serde::{Deserialize, Serialize};

use crate::digest::sha256_hex;
use crate::error::{DocMindError, Result};

/// Verified SHA-256 of the cloud NVIDIA L4 PyTorch 2.14.1 FP32 golden bridge fixture.
pub const EXPECTED_BRIDGE_FIXTURE_SHA256: &str =
  "dcbfbcf29d582a5ef2638e07af86ab2b501456e13ca1c6fd702515f86c99bc5a";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BridgeConfig {
  pub d_model: usize,
  pub d_ff: usize,
  pub lora_r: usize,
  pub lora_alpha: f32,
  pub num_grades: usize,
  pub rms_eps: f64,
  pub calibrated_temperature: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoldenOutputs {
  pub embeddings: Vec<Vec<f32>>,
  pub raw_logits: Vec<Vec<f32>>,
  pub calibrated_probs: Vec<Vec<f32>>,
  pub jev_scores: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FixtureMetadata {
  pub project: String,
  pub gpu_trained_on: String,
  pub pytorch_version: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BridgeFixture {
  pub metadata: FixtureMetadata,
  pub config: BridgeConfig,
  pub weights: BTreeMap<String, serde_json::Value>,
  pub test_inputs: Vec<Vec<f32>>,
  pub test_gold_grades: Vec<usize>,
  pub pytorch_golden_outputs: GoldenOutputs,
}

#[derive(Debug, Clone, Serialize)]
pub struct ForwardOutputs {
  pub embeddings: Vec<Vec<f32>>,
  pub raw_logits: Vec<Vec<f32>>,
  pub calibrated_probs: Vec<Vec<f32>>,
  pub jev_scores: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityReport {
  pub embedding_max_abs_err: f32,
  pub raw_logits_max_abs_err: f32,
  pub calibrated_probs_max_abs_err: f32,
  pub jev_score_max_abs_err: f32,
  pub worst_abs_err: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorHeaderEntry {
  pub name: String,
  pub dtype: String,
  pub shape: Vec<usize>,
  pub data_offsets: [usize; 2],
}

#[derive(Debug, Clone, Serialize)]
pub struct SafetensorsHeaderSummary {
  pub total_bytes: usize,
  pub header_json_bytes: usize,
  pub tensor_count: usize,
  pub total_f32_params: usize,
  pub sha256: String,
  pub tensors: Vec<TensorHeaderEntry>,
}

/// Resolves the default golden fixture path relative to the workspace root.
#[must_use]
pub fn default_fixture_path() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR"))
    .join("..")
    .join("..")
    .join("fixtures")
    .join("bridge_fixture.json")
}

/// Loads `bridge_fixture.json` and enforces fail-closed SHA-256 tamper verification.
pub fn load_bridge_fixture_verified(path: &Path) -> Result<(BridgeFixture, String)> {
  let raw_bytes = fs::read(path)?;
  let actual_sha = sha256_hex(&raw_bytes);
  if actual_sha != EXPECTED_BRIDGE_FIXTURE_SHA256 {
    return Err(DocMindError::FixtureTampered {
      expected: EXPECTED_BRIDGE_FIXTURE_SHA256.to_string(),
      actual: actual_sha,
    });
  }
  let fixture: BridgeFixture = serde_json::from_slice(&raw_bytes)?;
  validate_config(&fixture.config)?;
  Ok((fixture, actual_sha))
}

fn validate_config(cfg: &BridgeConfig) -> Result<()> {
  if cfg.d_model == 0 || cfg.d_ff == 0 || cfg.lora_r == 0 || cfg.num_grades == 0 {
    return Err(DocMindError::Validation(
      "model dimensions, lora_r, and num_grades must be non-zero".to_string(),
    ));
  }
  if !(cfg.calibrated_temperature.is_finite() && cfg.calibrated_temperature > 0.0) {
    return Err(DocMindError::Validation(
      "calibrated_temperature must be positive and finite".to_string(),
    ));
  }
  if !(cfg.rms_eps.is_finite() && cfg.rms_eps > 0.0) {
    return Err(DocMindError::Validation(
      "rms_eps must be positive and finite".to_string(),
    ));
  }
  Ok(())
}

fn parse_flat_f32_and_shape(val: &serde_json::Value) -> Result<(Vec<usize>, Vec<f32>)> {
  let outer = val
    .as_array()
    .ok_or_else(|| DocMindError::Validation("expected JSON array for tensor".to_string()))?;
  let first = outer
    .first()
    .ok_or_else(|| DocMindError::Validation("tensor array cannot be empty".to_string()))?;
  if let Some(inner_arr) = first.as_array() {
    let rows = outer.len();
    let cols = inner_arr.len();
    let mut flat = Vec::with_capacity(rows * cols);
    for row_val in outer {
      let row = row_val
        .as_array()
        .ok_or_else(|| DocMindError::Validation("expected 2D row array".to_string()))?;
      if row.len() != cols {
        return Err(DocMindError::Validation(
          "ragged 2D tensor row detected".to_string(),
        ));
      }
      for elem in row {
        let num = elem.as_f64().ok_or_else(|| {
          DocMindError::Validation("expected numeric 2D tensor value".to_string())
        })?;
        flat.push(num as f32);
      }
    }
    Ok((vec![rows, cols], flat))
  } else {
    let mut flat = Vec::with_capacity(outer.len());
    for elem in outer {
      let num = elem
        .as_f64()
        .ok_or_else(|| DocMindError::Validation("expected numeric 1D tensor value".to_string()))?;
      flat.push(num as f32);
    }
    Ok((vec![outer.len()], flat))
  }
}

/// Deterministically serializes the 7 F32 bridge tensors into a zero-pickle `.safetensors` buffer.
///
/// Uses a single metadata key (`format=pt`) and `BTreeMap` tensor ordering so the serialized
/// bytes and header SHA-256 are 100% deterministic across runs and operating systems.
pub fn pack_weights_to_safetensors_bytes(
  weights: &BTreeMap<String, serde_json::Value>,
) -> Result<Vec<u8>> {
  let mut raw_buffers: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
  for (name, json_val) in weights {
    let (shape, floats) = parse_flat_f32_and_shape(json_val)?;
    let mut byte_buf = Vec::with_capacity(floats.len() * 4);
    for v in floats {
      byte_buf.extend_from_slice(&v.to_le_bytes());
    }
    raw_buffers.insert(name.clone(), (shape, byte_buf));
  }

  let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
  for (name, (shape, byte_buf)) in &raw_buffers {
    let view = TensorView::new(SafeDtype::F32, shape.clone(), byte_buf)?;
    views.insert(name.clone(), view);
  }

  let mut meta = HashMap::with_capacity(1);
  meta.insert("format".to_string(), "pt".to_string());
  let serialized = safetensors::tensor::serialize(views, Some(meta))?;
  Ok(serialized)
}

/// Audits the 8-byte little-endian header length, JSON metadata, and tensor payload offsets
/// without executing untrusted bytecode (zero-pickle security guarantee).
pub fn inspect_safetensors_header(st_bytes: &[u8]) -> Result<SafetensorsHeaderSummary> {
  if st_bytes.len() < 8 {
    return Err(DocMindError::Safetensors(
      "buffer shorter than 8-byte u64 header prefix".to_string(),
    ));
  }
  let mut len_bytes = [0u8; 8];
  len_bytes.copy_from_slice(&st_bytes[..8]);
  let header_len = usize::try_from(u64::from_le_bytes(len_bytes))
    .map_err(|_| DocMindError::Safetensors("header length exceeds usize".to_string()))?;
  let header_end = 8usize
    .checked_add(header_len)
    .ok_or_else(|| DocMindError::Safetensors("header length overflow".to_string()))?;
  if header_end > st_bytes.len() {
    return Err(DocMindError::Safetensors(
      "header length exceeds safetensors buffer".to_string(),
    ));
  }
  let payload_len = st_bytes.len() - header_end;
  let header_map: BTreeMap<String, serde_json::Value> =
    serde_json::from_slice(&st_bytes[8..header_end])?;

  let mut tensors = Vec::new();
  let mut total_f32_params = 0usize;
  for (name, entry) in header_map {
    if name == "__metadata__" {
      continue;
    }
    let dtype = entry
      .get("dtype")
      .and_then(|v| v.as_str())
      .ok_or_else(|| DocMindError::Safetensors(format!("missing dtype for {name}")))?
      .to_string();
    let shape_arr = entry
      .get("shape")
      .and_then(|v| v.as_array())
      .ok_or_else(|| DocMindError::Safetensors(format!("missing shape for {name}")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut elem_count = 1usize;
    for dim in shape_arr {
      let d = usize::try_from(
        dim
          .as_u64()
          .ok_or_else(|| DocMindError::Safetensors(format!("invalid shape dim in {name}")))?,
      )
      .map_err(|_| DocMindError::Safetensors(format!("shape dim overflow in {name}")))?;
      shape.push(d);
      elem_count = elem_count
        .checked_mul(d)
        .ok_or_else(|| DocMindError::Safetensors(format!("element count overflow in {name}")))?;
    }
    let off_arr = entry
      .get("data_offsets")
      .and_then(|v| v.as_array())
      .ok_or_else(|| DocMindError::Safetensors(format!("missing data_offsets for {name}")))?;
    if off_arr.len() != 2 {
      return Err(DocMindError::Safetensors(format!(
        "invalid data_offsets length for {name}"
      )));
    }
    let start = usize::try_from(
      off_arr[0]
        .as_u64()
        .ok_or_else(|| DocMindError::Safetensors(format!("invalid start offset for {name}")))?,
    )
    .map_err(|_| DocMindError::Safetensors(format!("offset overflow for {name}")))?;
    let end = usize::try_from(
      off_arr[1]
        .as_u64()
        .ok_or_else(|| DocMindError::Safetensors(format!("invalid end offset for {name}")))?,
    )
    .map_err(|_| DocMindError::Safetensors(format!("offset overflow for {name}")))?;
    if start > end || end > payload_len {
      return Err(DocMindError::Safetensors(format!(
        "out-of-bounds tensor offsets [{start}, {end}] for payload {payload_len} in {name}"
      )));
    }
    if dtype == "F32" {
      total_f32_params += elem_count;
    }
    tensors.push(TensorHeaderEntry {
      name,
      dtype,
      shape,
      data_offsets: [start, end],
    });
  }

  Ok(SafetensorsHeaderSummary {
    total_bytes: st_bytes.len(),
    header_json_bytes: header_len,
    tensor_count: tensors.len(),
    total_f32_params,
    sha256: sha256_hex(st_bytes),
    tensors,
  })
}

pub fn flatten_2d(rows: &[Vec<f32>]) -> Result<(usize, usize, Vec<f32>)> {
  let batch = rows.len();
  let cols = rows
    .first()
    .ok_or_else(|| DocMindError::Validation("empty batch inputs".to_string()))?
    .len();
  let mut flat = Vec::with_capacity(batch * cols);
  for r in rows {
    if r.len() != cols {
      return Err(DocMindError::Validation(
        "inconsistent feature dimension in batch".to_string(),
      ));
    }
    flat.extend_from_slice(r);
  }
  Ok((batch, cols, flat))
}

pub fn max_abs_diff_2d(a: &[Vec<f32>], b: &[Vec<f32>]) -> Result<f32> {
  if a.len() != b.len() {
    return Err(DocMindError::Validation(
      "batch length mismatch in 2D comparison".to_string(),
    ));
  }
  let mut max_err = 0.0_f32;
  for (ra, rb) in a.iter().zip(b.iter()) {
    if ra.len() != rb.len() {
      return Err(DocMindError::Validation(
        "column length mismatch in 2D comparison".to_string(),
      ));
    }
    for (&va, &vb) in ra.iter().zip(rb.iter()) {
      max_err = max_err.max((va - vb).abs());
    }
  }
  Ok(max_err)
}

pub fn max_abs_diff_1d(a: &[f32], b: &[f32]) -> Result<f32> {
  if a.len() != b.len() {
    return Err(DocMindError::Validation(
      "length mismatch in 1D comparison".to_string(),
    ));
  }
  let mut max_err = 0.0_f32;
  for (&va, &vb) in a.iter().zip(b.iter()) {
    max_err = max_err.max((va - vb).abs());
  }
  Ok(max_err)
}

pub fn compute_parity(actual: &ForwardOutputs, golden: &GoldenOutputs) -> Result<ParityReport> {
  let embedding_max_abs_err = max_abs_diff_2d(&actual.embeddings, &golden.embeddings)?;
  let raw_logits_max_abs_err = max_abs_diff_2d(&actual.raw_logits, &golden.raw_logits)?;
  let calibrated_probs_max_abs_err =
    max_abs_diff_2d(&actual.calibrated_probs, &golden.calibrated_probs)?;
  let jev_score_max_abs_err = max_abs_diff_1d(&actual.jev_scores, &golden.jev_scores)?;
  let worst_abs_err = embedding_max_abs_err
    .max(raw_logits_max_abs_err)
    .max(calibrated_probs_max_abs_err)
    .max(jev_score_max_abs_err);
  Ok(ParityReport {
    embedding_max_abs_err,
    raw_logits_max_abs_err,
    calibrated_probs_max_abs_err,
    jev_score_max_abs_err,
    worst_abs_err,
  })
}

pub fn assert_parity_under_threshold(name: &str, rep: &ParityReport, limit: f32) -> Result<()> {
  if rep.worst_abs_err >= limit || !rep.worst_abs_err.is_finite() {
    return Err(DocMindError::ParityExceeded {
      engine: name.to_string(),
      worst: rep.worst_abs_err,
      limit,
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn verified_fixture_packs_deterministically_and_rejects_one_byte_tampering() -> Result<()> {
    let path = default_fixture_path();
    let (fixture, sha) = load_bridge_fixture_verified(&path)?;
    assert_eq!(sha, EXPECTED_BRIDGE_FIXTURE_SHA256);

    let st_a = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let st_b = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    assert_eq!(st_a, st_b);

    let info = inspect_safetensors_header(&st_a)?;
    assert_eq!(info.tensor_count, 7);
    assert_eq!(info.total_f32_params, 18_368);

    // Reverse red gate: 1-byte tamper must trigger FixtureTampered
    let mut raw = fs::read(&path)?;
    if let Some(last) = raw.last_mut() {
      *last ^= 0x01;
    }
    let tmp = std::env::temp_dir().join("docmind_tampered_fixture_test.json");
    fs::write(&tmp, &raw)?;
    let res = load_bridge_fixture_verified(&tmp);
    let _ = fs::remove_file(&tmp);
    assert!(matches!(res, Err(DocMindError::FixtureTampered { .. })));

    // Reverse red gate: forged 8-byte header length exceeding buffer must fail closed
    let mut bad_header = vec![0u8; 16];
    bad_header[..8].copy_from_slice(&999_999u64.to_le_bytes());
    assert!(matches!(
      inspect_safetensors_header(&bad_header),
      Err(DocMindError::Safetensors(_))
    ));
    Ok(())
  }
}
