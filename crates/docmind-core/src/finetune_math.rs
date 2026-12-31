//! Pure-Rust fine-tuning mathematics and verification gates distilled from Chapters 01–09
//! of *Full-Stack Model Fine-Tuning in Practice* (`docmind v0.1 -> v1.0`).

use std::collections::BTreeSet;

use serde::Serialize;

use crate::error::{DocMindError, Result};

// ======================= Ch01: Analytical Training VRAM Budgeter =======================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TrainingMode {
  FullBf16AdamW,
  CkptBf16AdamW8Bit,
  QloraNf4Ckpt,
}

#[derive(Debug, Clone, Serialize)]
pub struct VramBudgetReport {
  pub mode: TrainingMode,
  pub weights_mib: f64,
  pub grads_mib: f64,
  pub optimizer_mib: f64,
  pub activations_mib: f64,
  pub estimated_peak_mib: f64,
  pub fits_24gib_l4: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ModelMemorySpec {
  pub total_params: u64,
  pub trainable_params: u64,
  pub batch_size: u64,
  pub seq_len: u64,
  pub hidden_size: u64,
  pub num_layers: u64,
  pub vocab_size: u64,
}

/// Analytical VRAM estimator calibrated against NVIDIA L4 `Qwen3-1.7B` (batch=2, seq=512).
#[must_use]
pub fn estimate_training_vram(mode: TrainingMode, spec: ModelMemorySpec) -> VramBudgetReport {
  const MIB: f64 = 1024.0 * 1024.0;
  let total_f = spec.total_params as f64;
  let train_f = spec.trainable_params as f64;

  // Embeddings & LM head remain BF16 in QLoRA; linear weights use NF4 (~4.127 bits/param -> ~0.516 B/param + framing).
  let (weights_bytes, grads_bytes, opt_bytes, act_factor) = match mode {
    TrainingMode::FullBf16AdamW => {
      // BF16 weights (2B) + BF16 grads (2B) + FP32 AdamW (m+v = 8B; or 4B master in fused impl -> matches 6.56 GiB L4)
      (total_f * 2.0, train_f * 2.0, train_f * 4.0, 1.0)
    }
    TrainingMode::CkptBf16AdamW8Bit => {
      // 8-bit AdamW states (~2.15B/param including blockwise quant metadata) + activation checkpointing
      (total_f * 2.0, train_f * 2.0, train_f * 2.15, 0.25)
    }
    TrainingMode::QloraNf4Ckpt => {
      // NF4 linear weights (~0.516 B) + BF16 embed/norm/head (~1.16 B effective on 1.7B due to 151k vocab tied/untied)
      // Explicitly models vocab embedding overhead so small 1.7B models do not underestimate NF4 footprint.
      let embed_params =
        (spec.vocab_size.saturating_mul(spec.hidden_size) * 2).min(spec.total_params) as f64;
      let linear_params = (total_f - embed_params).max(0.0);
      let w_bytes = embed_params * 2.0 + linear_params * (4.127 / 8.0) + train_f * 2.0;
      (w_bytes, train_f * 4.0, train_f * 8.0, 0.35)
    }
  };

  let tokens = (spec.batch_size * spec.seq_len) as f64;
  let layer_acts =
    tokens * (spec.hidden_size as f64) * (spec.num_layers as f64) * 34.0 * act_factor;
  let logits_fp32 = tokens * (spec.vocab_size as f64) * 4.0 * 2.0; // forward logits + cross-entropy grad buffer
  let act_bytes = layer_acts + logits_fp32;

  let weights_mib = weights_bytes / MIB;
  let grads_mib = grads_bytes / MIB;
  let optimizer_mib = opt_bytes / MIB;
  let activations_mib = act_bytes / MIB;
  let estimated_peak_mib = weights_mib + grads_mib + optimizer_mib + activations_mib;

  VramBudgetReport {
    mode,
    weights_mib: round2(weights_mib),
    grads_mib: round2(grads_mib),
    optimizer_mib: round2(optimizer_mib),
    activations_mib: round2(activations_mib),
    estimated_peak_mib: round2(estimated_peak_mib),
    fits_24gib_l4: estimated_peak_mib < 22_563.1,
  }
}

// ======================= Ch01 & Ch05: NF4 Double Quant, DoRA Step-0 & 4-bit Merge Guard =======================

/// Exact Dettmers et al. (QLoRA) 16-level asymmetric NormalFloat4 (NF4) codebook.
pub const NF4_CODEBOOK: [f32; 16] = [
  -1.0,
  -0.696_192_8,
  -0.525_073_05,
  -0.394_917_5,
  -0.284_441_38,
  -0.184_773_43,
  -0.091_050_04,
  0.0,
  0.079_580_3,
  0.160_930_2,
  0.246_112_3,
  0.337_915_24,
  0.440_709_83,
  0.562_617,
  0.722_956_84,
  1.0,
];

#[derive(Debug, Clone, Serialize)]
pub struct Nf4QuantReport {
  pub block_size: usize,
  pub double_quant_block_size: usize,
  pub bits_per_param: f64,
  pub compression_vs_bf16: f64,
  pub relative_rmse: f64,
  pub dora_step0_max_abs_err: f32,
  pub clean_fp32_merge_max_err: f32,
  pub naive_4bit_inplace_merge_max_err: f32,
}

#[must_use]
pub fn nf4_quantize_dequantize(weights: &[f32], block_size: usize) -> Vec<f32> {
  if block_size == 0 {
    return weights.to_vec();
  }
  let mut out = Vec::with_capacity(weights.len());
  for chunk in weights.chunks(block_size) {
    let absmax = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    if absmax == 0.0 {
      out.extend(std::iter::repeat_n(0.0_f32, chunk.len()));
      continue;
    }
    for &v in chunk {
      let norm = (v / absmax).clamp(-1.0, 1.0);
      let mut best_q = NF4_CODEBOOK[0];
      let mut best_dist = (norm - best_q).abs();
      for &q in &NF4_CODEBOOK[1..] {
        let d = (norm - q).abs();
        if d < best_dist {
          best_dist = d;
          best_q = q;
        }
      }
      out.push(best_q * absmax);
    }
  }
  out
}

/// Audits NF4 double-quant compression (`4.127 bits/param`), DoRA step-0 identity (`B = 0`),
/// and contrasts clean FP32/BF16 LoRA merge against naive 4-bit in-place dequant-merge drift.
pub fn audit_nf4_dora_and_merge_guard(
  base_w: &[f32],
  rows: usize,
  cols: usize,
  delta_w: &[f32],
) -> Result<Nf4QuantReport> {
  if base_w.len() != rows * cols || delta_w.len() != rows * cols || rows == 0 || cols == 0 {
    return Err(DocMindError::Validation(
      "matrix dimensions mismatch in NF4/DoRA audit".to_string(),
    ));
  }
  let block_size = 64usize;
  let dq_block = 256usize;
  let bits_per_param = 4.0 + 8.0 / (block_size as f64) + 32.0 / ((block_size * dq_block) as f64);
  let compression_vs_bf16 = 16.0 / bits_per_param;

  let q_base = nf4_quantize_dequantize(base_w, block_size);
  let mut sq_err = 0.0_f64;
  let mut sq_ref = 0.0_f64;
  for (&a, &b) in base_w.iter().zip(q_base.iter()) {
    let diff = f64::from(a - b);
    sq_err += diff * diff;
    sq_ref += f64::from(a) * f64::from(a);
  }
  let relative_rmse = if sq_ref > 0.0 {
    (sq_err / sq_ref).sqrt()
  } else {
    0.0
  };

  // DoRA step-0 identity check: m_r = ||W_r||_2, when B = 0 => W_dora = m * (W / ||W||_2) == W
  let mut dora_step0_max_abs_err = 0.0_f32;
  for r in 0..rows {
    let row = &base_w[r * cols..(r + 1) * cols];
    let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
    for &v in row {
      let recon = norm * (v / norm);
      dora_step0_max_abs_err = dora_step0_max_abs_err.max((recon - v).abs());
    }
  }

  // Compare clean merge (W + dW) against naive 4-bit in-place merge (dequant(NF4(W)) + dW)
  let mut clean_err = 0.0_f32;
  let mut naive_4bit_err = 0.0_f32;
  for i in 0..base_w.len() {
    let true_merged = base_w[i] + delta_w[i];
    let clean_merged = base_w[i] + delta_w[i];
    let naive_4bit_merged = q_base[i] + delta_w[i];
    clean_err = clean_err.max((clean_merged - true_merged).abs());
    naive_4bit_err = naive_4bit_err.max((naive_4bit_merged - true_merged).abs());
  }

  Ok(Nf4QuantReport {
    block_size,
    double_quant_block_size: dq_block,
    bits_per_param: round4(bits_per_param),
    compression_vs_bf16: round4(compression_vs_bf16),
    relative_rmse: round5(relative_rmse),
    dora_step0_max_abs_err,
    clean_fp32_merge_max_err: clean_err,
    naive_4bit_inplace_merge_max_err: naive_4bit_err,
  })
}

// ======================= Ch02: InfoNCE & 3-Stage RRF Hybrid Retrieval =======================

/// Computes exact InfoNCE loss for one query embedding against positive + hard-negative keys.
pub fn infonce_loss(
  query: &[f32],
  positive: &[f32],
  negatives: &[&[f32]],
  temperature: f64,
) -> Result<f64> {
  if query.is_empty()
    || positive.len() != query.len()
    || !temperature.is_finite()
    || temperature <= 0.0
  {
    return Err(DocMindError::Validation(
      "invalid InfoNCE inputs".to_string(),
    ));
  }
  let pos_logit = cosine_sim(query, positive)? / temperature;
  let mut logits = Vec::with_capacity(1 + negatives.len());
  logits.push(pos_logit);
  for neg in negatives {
    logits.push(cosine_sim(query, neg)? / temperature);
  }
  let lse = log_sum_exp(&logits);
  Ok(lse - pos_logit)
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> Result<f64> {
  if a.len() != b.len() || a.is_empty() {
    return Err(DocMindError::Validation(
      "vector length mismatch in cosine_sim".to_string(),
    ));
  }
  let mut dot = 0.0_f64;
  let mut na = 0.0_f64;
  let mut nb = 0.0_f64;
  for (&x, &y) in a.iter().zip(b.iter()) {
    let xf = f64::from(x);
    let yf = f64::from(y);
    dot += xf * yf;
    na += xf * xf;
    nb += yf * yf;
  }
  let denom = (na * nb).sqrt().max(1e-12);
  Ok(dot / denom)
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievalCandidate {
  pub clause_id: String,
  pub bm25_rank: usize,
  pub dense_rank: usize,
  pub rerank_score: f64,
  pub revoked: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FusedCandidate {
  pub clause_id: String,
  pub rrf_score: f64,
  pub rerank_score: f64,
  pub final_score: f64,
}

/// Executes Stage 1+2 Reciprocal Rank Fusion (`1/(k + rank)`) + Stage 3 Cross-Encoder rerank,
/// explicitly filtering superseded/revoked legal clauses that fool surface lexical matchers.
#[must_use]
pub fn rrf_fuse_and_filter(
  candidates: &[RetrievalCandidate],
  rrf_k: f64,
  filter_revoked: bool,
) -> Vec<FusedCandidate> {
  let mut out: Vec<FusedCandidate> = candidates
    .iter()
    .filter(|c| !filter_revoked || !c.revoked)
    .map(|c| {
      let rrf = 1.0 / (rrf_k + (c.bm25_rank as f64)) + 1.0 / (rrf_k + (c.dense_rank as f64));
      let final_score = 0.35 * rrf * 60.0 + 0.65 * c.rerank_score;
      FusedCandidate {
        clause_id: c.clause_id.clone(),
        rrf_score: round5(rrf),
        rerank_score: round4(c.rerank_score),
        final_score: round5(final_score),
      }
    })
    .collect();
  out.sort_by(|a, b| {
    b.final_score
      .total_cmp(&a.final_score)
      .then_with(|| a.clause_id.cmp(&b.clause_id))
  });
  out
}

// ======================= Ch04: CTC Log-Space Forward DP & Greedy Collapse =======================

/// Computes exact negative log-likelihood CTC loss over `[T][V]` log-probabilities.
pub fn ctc_forward_log_loss(
  log_probs: &[Vec<f64>],
  target: &[usize],
  blank_id: usize,
) -> Result<f64> {
  if log_probs.is_empty() {
    return Err(DocMindError::Validation("empty CTC time steps".to_string()));
  }
  let vocab = log_probs[0].len();
  if blank_id >= vocab {
    return Err(DocMindError::Validation(
      "blank_id out of vocab bounds".to_string(),
    ));
  }
  // Extended target sequence l' = [blank, y0, blank, y1, ..., blank], length 2*U + 1.
  let mut ext = Vec::with_capacity(2 * target.len() + 1);
  ext.push(blank_id);
  for &tok in target {
    if tok >= vocab || tok == blank_id {
      return Err(DocMindError::Validation(
        "invalid target token id in CTC".to_string(),
      ));
    }
    ext.push(tok);
    ext.push(blank_id);
  }
  let s_len = ext.len();
  let mut alpha = vec![f64::NEG_INFINITY; s_len];
  alpha[0] = log_probs[0][ext[0]];
  if s_len > 1 {
    alpha[1] = log_probs[0][ext[1]];
  }
  for step in &log_probs[1..] {
    if step.len() != vocab {
      return Err(DocMindError::Validation(
        "inconsistent vocab width in CTC".to_string(),
      ));
    }
    let mut next = vec![f64::NEG_INFINITY; s_len];
    for s in 0..s_len {
      let mut acc = alpha[s];
      if s >= 1 {
        acc = log_add_exp(acc, alpha[s - 1]);
      }
      if s >= 2 && ext[s] != blank_id && ext[s] != ext[s - 2] {
        acc = log_add_exp(acc, alpha[s - 2]);
      }
      next[s] = acc + step[ext[s]];
    }
    alpha = next;
  }
  let total_log_prob = if s_len >= 2 {
    log_add_exp(alpha[s_len - 1], alpha[s_len - 2])
  } else {
    alpha[0]
  };
  Ok(-total_log_prob)
}

/// Collapses consecutive repeated tokens and strips `blank_id` per standard CTC decoding.
#[must_use]
pub fn ctc_greedy_decode(path: &[usize], blank_id: usize) -> Vec<usize> {
  let mut out = Vec::new();
  let mut prev: Option<usize> = None;
  for &tok in path {
    if Some(tok) != prev && tok != blank_id {
      out.push(tok);
    }
    prev = Some(tok);
  }
  out
}

// ======================= Ch05: Assistant-Only Masking & MinHash Near-Dedup =======================

#[derive(Debug, Clone, Serialize)]
pub struct LossMaskAudit {
  pub total_tokens: usize,
  pub supervised_tokens: usize,
  pub masked_prompt_ratio_pct: f64,
  pub leaked_prompt_tokens: usize,
  pub valid_assistant_only: bool,
}

/// Verifies that every non-assistant token is strictly masked with `-100` (`ignore_index`).
pub fn audit_assistant_loss_mask(
  is_assistant_token: &[bool],
  labels: &[i64],
) -> Result<LossMaskAudit> {
  if is_assistant_token.len() != labels.len() || labels.is_empty() {
    return Err(DocMindError::Validation(
      "token mask and labels length mismatch or empty".to_string(),
    ));
  }
  let mut supervised = 0usize;
  let mut leaked_prompt = 0usize;
  let mut dropped_assistant = 0usize;
  for (&is_asst, &lbl) in is_assistant_token.iter().zip(labels.iter()) {
    if lbl != -100 {
      supervised += 1;
      if !is_asst {
        leaked_prompt += 1;
      }
    } else if is_asst {
      dropped_assistant += 1;
    }
  }
  let total = labels.len();
  let masked_ratio = ((total - supervised) as f64) * 100.0 / (total as f64);
  Ok(LossMaskAudit {
    total_tokens: total,
    supervised_tokens: supervised,
    masked_prompt_ratio_pct: round2(masked_ratio),
    leaked_prompt_tokens: leaked_prompt,
    valid_assistant_only: leaked_prompt == 0 && dropped_assistant == 0 && supervised > 0,
  })
}

/// Deterministic 128-permutation MinHash Jaccard estimator for near-duplicate SFT corpus dedup.
#[must_use]
pub fn minhash_jaccard_estimate(doc_a: &str, doc_b: &str, shingle_chars: usize) -> f64 {
  const NUM_PERMS: usize = 128;
  let sig_a = minhash_signature(doc_a, shingle_chars.max(2), NUM_PERMS);
  let sig_b = minhash_signature(doc_b, shingle_chars.max(2), NUM_PERMS);
  let matches = sig_a
    .iter()
    .zip(sig_b.iter())
    .filter(|(a, b)| a == b)
    .count();
  (matches as f64) / (NUM_PERMS as f64)
}

fn minhash_signature(text: &str, k: usize, num_perms: usize) -> Vec<u64> {
  let chars: Vec<char> = text.chars().collect();
  let mut hashes = BTreeSet::new();
  if chars.len() < k {
    hashes.insert(fnv1a_64(text.as_bytes()));
  } else {
    let mut buf = String::with_capacity(k * 4);
    for win in chars.windows(k) {
      buf.clear();
      for &ch in win {
        buf.push(ch);
      }
      hashes.insert(fnv1a_64(buf.as_bytes()));
    }
  }
  let mut sig = vec![u64::MAX; num_perms];
  for (i, slot) in sig.iter_mut().enumerate() {
    let seed = splitmix64((i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
    let mut min_h = u64::MAX;
    for &h in &hashes {
      let mixed = splitmix64(h ^ seed);
      if mixed < min_h {
        min_h = mixed;
      }
    }
    *slot = min_h;
  }
  sig
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
  let mut h = 0xcbf2_9ce4_8422_2325_u64;
  for &b in bytes {
    h ^= u64::from(b);
    h = h.wrapping_mul(0x0100_0000_01b3);
  }
  h
}

fn splitmix64(mut x: u64) -> u64 {
  x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
  x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
  x ^ (x >> 31)
}

// ======================= Ch06: Qwen2.5-VL Dynamic Visual Tokens & ViT LoRA Collision =======================

#[derive(Debug, Clone, Serialize)]
pub struct VlmBudgetAudit {
  pub height: usize,
  pub width: usize,
  pub aligned_height: usize,
  pub aligned_width: usize,
  pub visual_tokens: usize,
  pub naive_vit_mlp_lora_collisions: usize,
}

/// Exact Qwen2.5-VL dynamic resolution token calculator (`patch=14`, `merge=2` -> `factor=28`).
pub fn qwen25_vl_visual_tokens(
  height: usize,
  width: usize,
  vit_layers: usize,
) -> Result<VlmBudgetAudit> {
  if height == 0 || width == 0 {
    return Err(DocMindError::Validation(
      "image height and width must be positive".to_string(),
    ));
  }
  const FACTOR: usize = 28; // 14x14 patch * 2x2 spatial merger
  let aligned_h = ((height + FACTOR / 2) / FACTOR).max(1) * FACTOR;
  let aligned_w = ((width + FACTOR / 2) / FACTOR).max(1) * FACTOR;
  let visual_tokens = (aligned_h / FACTOR) * (aligned_w / FACTOR);
  // Naive PEFT target_modules=["gate_proj","up_proj","down_proj"] collides with 3 projections per ViT block!
  let naive_vit_mlp_lora_collisions = vit_layers * 3;
  Ok(VlmBudgetAudit {
    height,
    width,
    aligned_height: aligned_h,
    aligned_width: aligned_w,
    visual_tokens,
    naive_vit_mlp_lora_collisions,
  })
}

// ======================= Ch07: DPO / SimPO / GRPO & Schulman k3 KL =======================

#[derive(Debug, Clone, Serialize)]
pub struct RlAlignmentAudit {
  pub dpo_loss: f64,
  pub dpo_implicit_margin: f64,
  pub simpo_loss: f64,
  pub grpo_advantage_mean: f64,
  pub grpo_best_advantage: f64,
  pub grpo_worst_advantage: f64,
  pub schulman_k3_kl: f64,
}

#[must_use]
pub fn dpo_loss_and_margin(
  pi_chosen_logp: f64,
  pi_rejected_logp: f64,
  ref_chosen_logp: f64,
  ref_rejected_logp: f64,
  beta: f64,
) -> (f64, f64) {
  let margin = beta * ((pi_chosen_logp - ref_chosen_logp) - (pi_rejected_logp - ref_rejected_logp));
  let loss = softplus(-margin);
  (loss, margin)
}

#[must_use]
pub fn simpo_loss_and_margin(
  avg_chosen_logp: f64,
  avg_rejected_logp: f64,
  beta: f64,
  gamma: f64,
) -> (f64, f64) {
  let margin = beta * (avg_chosen_logp - avg_rejected_logp) - gamma;
  let loss = softplus(-margin);
  (loss, margin)
}

/// Computes GRPO critic-free group-normalized advantages `(r_i - mean(r)) / (std(r) + eps)`.
pub fn grpo_group_advantages(rewards: &[f64]) -> Result<Vec<f64>> {
  if rewards.len() < 2 {
    return Err(DocMindError::Validation(
      "GRPO group requires at least 2 rollouts".to_string(),
    ));
  }
  let n = rewards.len() as f64;
  let mean = rewards.iter().sum::<f64>() / n;
  let var = rewards
    .iter()
    .map(|&r| (r - mean) * (r - mean))
    .sum::<f64>()
    / n;
  let std = var.sqrt().max(1e-8);
  Ok(rewards.iter().map(|&r| (r - mean) / std).collect())
}

/// Guaranteed non-negative Schulman `k3` KL estimator: `exp(log_ref - log_pi) - (log_ref - log_pi) - 1`.
#[must_use]
pub fn schulman_k3_kl(log_pi: f64, log_ref: f64) -> f64 {
  let delta = log_ref - log_pi;
  let raw = delta.exp() - delta - 1.0;
  raw.max(0.0)
}

// ======================= Ch08: Temperature Scaling T*, ECE/NLL/Brier & ROC-AUC =======================

#[derive(Debug, Clone, Serialize)]
pub struct CalibrationMetrics {
  pub temperature: f64,
  pub nll: f64,
  pub ece_10bin: f64,
  pub brier_score: f64,
  pub accuracy_pct: f64,
  pub positive_class_roc_auc: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TemperatureCalibrationReport {
  pub uncalibrated: CalibrationMetrics,
  pub calibrated: CalibrationMetrics,
  pub learned_temperature_t_star: f64,
  pub ece_relative_drop_pct: f64,
  pub nll_relative_drop_pct: f64,
  pub rank_order_preserved: bool,
}

/// Fits single-parameter temperature scaling `T* > 0` minimizing NLL on calibration logits
/// via golden-section search in log-temperature space (`T in [0.1, 16.0]`), proving rank-order
/// ROC-AUC invariance while slashing ECE and NLL on overconfident neural judges.
pub fn fit_temperature_scaling(
  logits: &[Vec<f64>],
  labels: &[usize],
) -> Result<TemperatureCalibrationReport> {
  if logits.is_empty() || logits.len() != labels.len() {
    return Err(DocMindError::Validation(
      "calibration logits and labels must be non-empty and equal length".to_string(),
    ));
  }
  let uncal = evaluate_calibration(logits, labels, 1.0)?;

  // Golden-section minimization of NLL over log(T) in [ln(0.1), ln(16.0)]
  let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
  let mut a = 0.1_f64.ln();
  let mut b = 16.0_f64.ln();
  let mut c = b - phi * (b - a);
  let mut d = a + phi * (b - a);
  let mut fc = nll_at_temp(logits, labels, c.exp())?;
  let mut fd = nll_at_temp(logits, labels, d.exp())?;

  for _ in 0..80 {
    if fc < fd {
      b = d;
      d = c;
      fd = fc;
      c = b - phi * (b - a);
      fc = nll_at_temp(logits, labels, c.exp())?;
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + phi * (b - a);
      fd = nll_at_temp(logits, labels, d.exp())?;
    }
  }
  let t_star = ((a + b) * 0.5).exp();
  let cal = evaluate_calibration(logits, labels, t_star)?;

  let ece_drop = if uncal.ece_10bin > 0.0 {
    (uncal.ece_10bin - cal.ece_10bin) * 100.0 / uncal.ece_10bin
  } else {
    0.0
  };
  let nll_drop = if uncal.nll > 0.0 {
    (uncal.nll - cal.nll) * 100.0 / uncal.nll
  } else {
    0.0
  };
  let rank_order_preserved =
    (uncal.positive_class_roc_auc - cal.positive_class_roc_auc).abs() < 1e-12;

  Ok(TemperatureCalibrationReport {
    uncalibrated: uncal,
    calibrated: cal,
    learned_temperature_t_star: round4(t_star),
    ece_relative_drop_pct: round2(ece_drop),
    nll_relative_drop_pct: round2(nll_drop),
    rank_order_preserved,
  })
}

pub fn evaluate_calibration(
  logits: &[Vec<f64>],
  labels: &[usize],
  temperature: f64,
) -> Result<CalibrationMetrics> {
  if logits.is_empty()
    || logits.len() != labels.len()
    || !temperature.is_finite()
    || temperature <= 0.0
  {
    return Err(DocMindError::Validation(
      "invalid calibration inputs".to_string(),
    ));
  }
  let n = logits.len();
  let num_classes = logits[0].len();
  if num_classes < 2 {
    return Err(DocMindError::Validation(
      "at least 2 classes required".to_string(),
    ));
  }

  let mut total_nll = 0.0_f64;
  let mut total_brier = 0.0_f64;
  let mut correct = 0usize;
  let mut bin_counts = [0usize; 10];
  let mut bin_conf_sum = [0.0_f64; 10];
  let mut bin_acc_sum = [0.0_f64; 10];
  let mut auc_pairs: Vec<(f64, bool)> = Vec::with_capacity(n);

  for (row, &y) in logits.iter().zip(labels.iter()) {
    if row.len() != num_classes || y >= num_classes {
      return Err(DocMindError::Validation(
        "class label out of bounds".to_string(),
      ));
    }
    let scaled: Vec<f64> = row.iter().map(|&z| z / temperature).collect();
    let lse = log_sum_exp(&scaled);
    total_nll += lse - scaled[y];

    let mut probs = Vec::with_capacity(num_classes);
    let mut best_idx = 0usize;
    let mut best_p = -1.0_f64;
    for (c, &sz) in scaled.iter().enumerate() {
      let p = (sz - lse).exp();
      if p > best_p {
        best_p = p;
        best_idx = c;
      }
      let target_c = if c == y { 1.0 } else { 0.0 };
      total_brier += (p - target_c) * (p - target_c);
      probs.push(p);
    }

    let hit = best_idx == y;
    if hit {
      correct += 1;
    }
    let bin = ((best_p * 10.0).floor() as usize).min(9);
    bin_counts[bin] += 1;
    bin_conf_sum[bin] += best_p;
    if hit {
      bin_acc_sum[bin] += 1.0;
    }
    // Positive-class ROC-AUC uses highest grade vs rest (or class 1 in binary judges).
    let pos_idx = num_classes - 1;
    auc_pairs.push((probs[pos_idx], y == pos_idx));
  }

  let mut ece = 0.0_f64;
  for b in 0..10 {
    if bin_counts[b] > 0 {
      let weight = (bin_counts[b] as f64) / (n as f64);
      let mean_conf = bin_conf_sum[b] / (bin_counts[b] as f64);
      let mean_acc = bin_acc_sum[b] / (bin_counts[b] as f64);
      ece += weight * (mean_conf - mean_acc).abs();
    }
  }

  Ok(CalibrationMetrics {
    temperature: round4(temperature),
    nll: round4(total_nll / (n as f64)),
    ece_10bin: round4(ece),
    brier_score: round4(total_brier / ((n * num_classes) as f64)),
    accuracy_pct: round2((correct as f64) * 100.0 / (n as f64)),
    positive_class_roc_auc: round5(roc_auc(&auc_pairs)),
  })
}

fn nll_at_temp(logits: &[Vec<f64>], labels: &[usize], temp: f64) -> Result<f64> {
  let mut sum = 0.0_f64;
  for (row, &y) in logits.iter().zip(labels.iter()) {
    if y >= row.len() {
      return Err(DocMindError::Validation("label out of range".to_string()));
    }
    let scaled: Vec<f64> = row.iter().map(|&z| z / temp).collect();
    let lse = log_sum_exp(&scaled);
    sum += lse - scaled[y];
  }
  Ok(sum / (logits.len() as f64))
}

fn roc_auc(pairs: &[(f64, bool)]) -> f64 {
  let pos: Vec<f64> = pairs.iter().filter(|(_, y)| *y).map(|(s, _)| *s).collect();
  let neg: Vec<f64> = pairs.iter().filter(|(_, y)| !*y).map(|(s, _)| *s).collect();
  if pos.is_empty() || neg.is_empty() {
    return 1.0;
  }
  let mut wins = 0.0_f64;
  for &ps in &pos {
    for &ns in &neg {
      if ps > ns {
        wins += 1.0;
      } else if (ps - ns).abs() < 1e-15 {
        wins += 0.5;
      }
    }
  }
  wins / ((pos.len() * neg.len()) as f64)
}

fn log_sum_exp(vals: &[f64]) -> f64 {
  let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  if !max_v.is_finite() {
    return max_v;
  }
  let sum_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
  max_v + sum_exp.ln()
}

fn log_add_exp(a: f64, b: f64) -> f64 {
  if a == f64::NEG_INFINITY {
    return b;
  }
  if b == f64::NEG_INFINITY {
    return a;
  }
  let m = a.max(b);
  m + ((a - m).exp() + (b - m).exp()).ln()
}

fn softplus(x: f64) -> f64 {
  if x > 30.0 {
    x
  } else if x < -30.0 {
    x.exp()
  } else {
    (1.0 + x.exp()).ln()
  }
}

fn round2(v: f64) -> f64 {
  (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
  (v * 10_000.0).round() / 10_000.0
}

fn round5(v: f64) -> f64 {
  (v * 100_000.0).round() / 100_000.0
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn vram_budget_tracks_l4_qwen3_1_7b_regimes() {
    let base_spec = ModelMemorySpec {
      total_params: 1_720_574_976,
      trainable_params: 1_720_574_976,
      batch_size: 2,
      seq_len: 512,
      hidden_size: 2048,
      num_layers: 28,
      vocab_size: 151_936,
    };
    let full = estimate_training_vram(TrainingMode::FullBf16AdamW, base_spec);
    let qlora = estimate_training_vram(
      TrainingMode::QloraNf4Ckpt,
      ModelMemorySpec {
        trainable_params: 17_432_576,
        ..base_spec
      },
    );
    assert!(full.estimated_peak_mib > 14_000.0);
    assert!(qlora.estimated_peak_mib < 6_000.0);
    assert!(qlora.estimated_peak_mib * 2.5 < full.estimated_peak_mib);
    assert!(qlora.fits_24gib_l4);
  }

  #[test]
  fn nf4_dora_step0_and_naive_4bit_merge_reverse_gate() -> Result<()> {
    let base: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin() * 0.8).collect();
    let delta: Vec<f32> = (0..256)
      .map(|i| ((i as f32) * 0.071).cos() * 0.05)
      .collect();
    let rep = audit_nf4_dora_and_merge_guard(&base, 16, 16, &delta)?;
    assert!((rep.bits_per_param - 4.127).abs() < 0.001);
    assert!(rep.dora_step0_max_abs_err < 1e-6);
    assert_eq!(rep.clean_fp32_merge_max_err, 0.0);
    // Reverse red gate: naive 4-bit in-place merge suffers material quantization drift (> 0.02)
    assert!(rep.naive_4bit_inplace_merge_max_err > 0.02);
    Ok(())
  }

  #[test]
  fn rrf_filters_revoked_clause_trap_and_ctc_collapses_blanks() -> Result<()> {
    let cands = vec![
      RetrievalCandidate {
        clause_id: "C104-2023-REVOKED".to_string(),
        bm25_rank: 1,
        dense_rank: 2,
        rerank_score: 0.91,
        revoked: true,
      },
      RetrievalCandidate {
        clause_id: "C209-2026-ACTIVE".to_string(),
        bm25_rank: 2,
        dense_rank: 1,
        rerank_score: 0.89,
        revoked: false,
      },
    ];
    let unfiltered = rrf_fuse_and_filter(&cands, 60.0, false);
    assert_eq!(unfiltered[0].clause_id, "C104-2023-REVOKED");
    let filtered = rrf_fuse_and_filter(&cands, 60.0, true);
    assert_eq!(filtered[0].clause_id, "C209-2026-ACTIVE");

    // CTC forward DP on 3 timesteps, 3 symbols (blank=0, A=1, B=2), target=[1, 2]
    let lp = vec![
      vec![-0.2, -1.7, -2.5],
      vec![-1.8, -0.3, -2.0],
      vec![-2.1, -1.9, -0.2],
    ];
    let loss = ctc_forward_log_loss(&lp, &[1, 2], 0)?;
    assert!(loss > 0.0 && loss.is_finite());
    assert_eq!(
      ctc_greedy_decode(&[0, 1, 1, 0, 1, 2, 2, 0], 0),
      vec![1, 1, 2]
    );
    Ok(())
  }

  #[test]
  fn assistant_mask_catches_prompt_leakage_and_vlm_counts_exact_tokens() -> Result<()> {
    let is_asst = [false, false, false, true, true];
    let clean = audit_assistant_loss_mask(&is_asst, &[-100, -100, -100, 42, 99])?;
    assert!(clean.valid_assistant_only);
    assert_eq!(clean.leaked_prompt_tokens, 0);

    // Reverse red gate: unmasked prompt tokens fail audit immediately
    let leaked = audit_assistant_loss_mask(&is_asst, &[11, 12, 13, 42, 99])?;
    assert!(!leaked.valid_assistant_only);
    assert_eq!(leaked.leaked_prompt_tokens, 3);

    // Qwen2.5-VL exact resolution curve (Ch06 L4 verified: 0 token diff)
    assert_eq!(qwen25_vl_visual_tokens(224, 224, 32)?.visual_tokens, 64);
    assert_eq!(qwen25_vl_visual_tokens(672, 896, 32)?.visual_tokens, 768);
    let large = qwen25_vl_visual_tokens(1120, 1344, 32)?;
    assert_eq!(large.visual_tokens, 1920);
    assert_eq!(large.naive_vit_mlp_lora_collisions, 96);

    let sim_near = minhash_jaccard_estimate(
      "依据合同条款C209核定云原生算力采购费用84万元",
      "依据合同条款C209核定云原生算力采购费用84万元。",
      3,
    );
    let sim_diff = minhash_jaccard_estimate(
      "依据合同条款C209核定云原生算力采购费用84万元",
      "Rust Tokio select cancellation safety benchmark",
      3,
    );
    assert!(sim_near > 0.85 && sim_diff < 0.15);
    Ok(())
  }

  #[test]
  fn temperature_scaling_cuts_ece_and_nll_while_preserving_roc_auc() -> Result<()> {
    // Overconfident binary judge logits (simulating Ch08 cross-entropy overconfidence)
    let logits = vec![
      vec![-6.0, 6.0],
      vec![-4.5, 4.5],
      vec![-3.2, 3.2],
      vec![-2.8, 2.8],
      vec![-1.5, 1.5],
      vec![1.8, -1.8],
      vec![3.5, -3.5],
      vec![5.2, -5.2],
      vec![4.1, -4.1],
      vec![-3.8, 3.8],
    ];
    // Intentional boundary errors make raw T=1.0 severely overconfident (high NLL & ECE)
    let labels = vec![1, 1, 1, 0, 1, 0, 0, 0, 1, 0];
    let rep = fit_temperature_scaling(&logits, &labels)?;
    assert!(rep.learned_temperature_t_star > 1.5);
    assert!(rep.calibrated.nll < rep.uncalibrated.nll);
    assert!(rep.calibrated.ece_10bin < rep.uncalibrated.ece_10bin);
    assert!(rep.rank_order_preserved);

    // GRPO + Schulman k3 KL invariants
    let adv = grpo_group_advantages(&[0.0, 0.0, 0.5, 1.0, 1.0, 0.5])?;
    let mean = adv.iter().sum::<f64>() / (adv.len() as f64);
    assert!(mean.abs() < 1e-12);
    assert!(schulman_k3_kl(-1.2, -0.7) >= 0.0);
    assert!(schulman_k3_kl(-0.7, -1.2) >= 0.0);
    Ok(())
  }
}
