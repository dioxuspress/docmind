mod gateway;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use docmind_burn::BurnDocMindEngine;
use docmind_candle::CandleDocMindEngine;
use docmind_core::finetune_math::{
  ModelMemorySpec, RetrievalCandidate, RlAlignmentAudit, TrainingMode, audit_assistant_loss_mask,
  audit_nf4_dora_and_merge_guard, ctc_forward_log_loss, ctc_greedy_decode, dpo_loss_and_margin,
  estimate_training_vram, fit_temperature_scaling, grpo_group_advantages, infonce_loss,
  minhash_jaccard_estimate, qwen25_vl_visual_tokens, rrf_fuse_and_filter, schulman_k3_kl,
  simpo_loss_and_margin,
};
use docmind_core::{
  DocMindError, ParityReport, Result, SafetensorsHeaderSummary, assert_parity_under_threshold,
  compute_parity, default_fixture_path, inspect_safetensors_header, load_bridge_fixture_verified,
  max_abs_diff_2d, pack_weights_to_safetensors_bytes,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct GoldenVerifyReport {
  fixture_sha256: String,
  gpu_trained_on: String,
  pytorch_version: String,
  safetensors_bytes: usize,
  safetensors_sha256: String,
  calibrated_temperature_t_star: f32,
  candle_unmerged_parity: ParityReport,
  candle_merged_vs_unmerged_logits_err: f32,
  burn_flex_parity: ParityReport,
  burn_merged_vs_unmerged_logits_err: f32,
  burn_missing_lora_scale_drift: f32,
  burn_untransposed_square_drift: f32,
  sample_rust_jev_scores: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct MemoryBudgetCliReport {
  full_bf16_adamw: docmind_core::finetune_math::VramBudgetReport,
  ckpt_bf16_adamw8bit: docmind_core::finetune_math::VramBudgetReport,
  qlora_nf4_ckpt: docmind_core::finetune_math::VramBudgetReport,
  nf4_dora_and_merge_guard: docmind_core::finetune_math::Nf4QuantReport,
}

#[derive(Debug, Serialize)]
struct RetrievalCtcCliReport {
  infonce_loss: f64,
  unfiltered_top1_clause: String,
  filtered_top1_clause: String,
  ctc_log_loss: f64,
  ctc_decoded: Vec<usize>,
  clean_mask_audit: docmind_core::finetune_math::LossMaskAudit,
  leaked_mask_audit: docmind_core::finetune_math::LossMaskAudit,
  minhash_near_dup_jaccard: f64,
  minhash_distinct_jaccard: f64,
  vlm_budget_1120x1344: docmind_core::finetune_math::VlmBudgetAudit,
}

#[derive(Debug, Serialize)]
struct RlCalibrationCliReport {
  rl_alignment: RlAlignmentAudit,
  temperature_calibration: docmind_core::finetune_math::TemperatureCalibrationReport,
}

#[derive(Debug, Serialize)]
struct BenchReport {
  verify_only: bool,
  fixture_sha256: String,
  safetensors: SafetensorsHeaderSummary,
  candle_parity_worst_abs_err: f32,
  burn_parity_worst_abs_err: f32,
  candle_merged_vs_unmerged_err: f32,
  safetensors_pack_us: f64,
  candle_batch8_merged_us: f64,
  candle_batch8_unmerged_us: f64,
  burn_flex_batch8_merged_us: f64,
  burn_flex_batch8_unmerged_us: f64,
  calibration_fit_us: f64,
  gateway_8_requests_us: f64,
  uncaught_hallucination_leaks: usize,
}

fn parse_fixture_arg(args: &[String]) -> PathBuf {
  let mut i = 0;
  while i < args.len() {
    if args[i] == "--fixture"
      && let Some(val) = args.get(i + 1)
    {
      return PathBuf::from(val);
    }
    i += 1;
  }
  default_fixture_path()
}

fn run_verify_golden(fixture_path: &Path) -> Result<GoldenVerifyReport> {
  let (fixture, sha) = load_bridge_fixture_verified(fixture_path)?;
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let header = inspect_safetensors_header(&st_bytes)?;

  let candle_engine = CandleDocMindEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;
  let c_unmerged = candle_engine.forward_batch(&fixture.test_inputs, false)?;
  let c_merged = candle_engine.forward_batch(&fixture.test_inputs, true)?;
  let c_parity = compute_parity(&c_unmerged, &fixture.pytorch_golden_outputs)?;
  assert_parity_under_threshold("Candle-0.11", &c_parity, 1.0e-5)?;
  let c_merge_err = max_abs_diff_2d(&c_unmerged.raw_logits, &c_merged.raw_logits)?;
  if c_merge_err >= 1.0e-5 {
    return Err(DocMindError::ParityExceeded {
      engine: "Candle-LoRA-Merge".to_string(),
      worst: c_merge_err,
      limit: 1.0e-5,
    });
  }

  let burn_engine = BurnDocMindEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;
  let b_unmerged = burn_engine.forward_batch(&fixture.test_inputs, false)?;
  let b_merged = burn_engine.forward_batch(&fixture.test_inputs, true)?;
  let b_parity = compute_parity(&b_unmerged, &fixture.pytorch_golden_outputs)?;
  assert_parity_under_threshold("Burn-0.22-Flex", &b_parity, 1.0e-5)?;
  let b_merge_err = max_abs_diff_2d(&b_unmerged.raw_logits, &b_merged.raw_logits)?;
  let (scale_drift, transpose_drift) =
    burn_engine.probe_square_transpose_and_lora_scale_traps(&fixture.test_inputs)?;

  let sample_scores = c_unmerged
    .jev_scores
    .iter()
    .take(4)
    .map(|v| (v * 10_000.0).round() / 10_000.0)
    .collect();

  Ok(GoldenVerifyReport {
    fixture_sha256: sha,
    gpu_trained_on: fixture.metadata.gpu_trained_on,
    pytorch_version: fixture.metadata.pytorch_version,
    safetensors_bytes: header.total_bytes,
    safetensors_sha256: header.sha256,
    calibrated_temperature_t_star: fixture.config.calibrated_temperature,
    candle_unmerged_parity: c_parity,
    candle_merged_vs_unmerged_logits_err: c_merge_err,
    burn_flex_parity: b_parity,
    burn_merged_vs_unmerged_logits_err: b_merge_err,
    burn_missing_lora_scale_drift: scale_drift,
    burn_untransposed_square_drift: transpose_drift,
    sample_rust_jev_scores: sample_scores,
  })
}

fn run_memory_budget() -> Result<MemoryBudgetCliReport> {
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
  let ckpt = estimate_training_vram(TrainingMode::CkptBf16AdamW8Bit, base_spec);
  let qlora = estimate_training_vram(
    TrainingMode::QloraNf4Ckpt,
    ModelMemorySpec {
      trainable_params: 17_432_576,
      ..base_spec
    },
  );
  let base: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin() * 0.8).collect();
  let delta: Vec<f32> = (0..256)
    .map(|i| ((i as f32) * 0.071).cos() * 0.05)
    .collect();
  let nf4 = audit_nf4_dora_and_merge_guard(&base, 16, 16, &delta)?;
  Ok(MemoryBudgetCliReport {
    full_bf16_adamw: full,
    ckpt_bf16_adamw8bit: ckpt,
    qlora_nf4_ckpt: qlora,
    nf4_dora_and_merge_guard: nf4,
  })
}

fn run_retrieval_ctc() -> Result<RetrievalCtcCliReport> {
  let q = [0.85_f32, 0.50, 0.10, 0.05];
  let pos = [0.88_f32, 0.45, 0.12, 0.02];
  let neg1 = [0.10_f32, -0.30, 0.90, 0.20];
  let neg2 = [-0.60_f32, 0.40, 0.50, 0.45];
  let loss = infonce_loss(&q, &pos, &[&neg1, &neg2], 0.07)?;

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
  let filtered = rrf_fuse_and_filter(&cands, 60.0, true);

  let lp = vec![
    vec![-0.2, -1.7, -2.5],
    vec![-1.8, -0.3, -2.0],
    vec![-2.1, -1.9, -0.2],
  ];
  let ctc_loss = ctc_forward_log_loss(&lp, &[1, 2], 0)?;
  let ctc_decoded = ctc_greedy_decode(&[0, 1, 1, 0, 1, 2, 2, 0], 0);

  let is_asst = [false, false, false, true, true];
  let clean_mask = audit_assistant_loss_mask(&is_asst, &[-100, -100, -100, 42, 99])?;
  let leaked_mask = audit_assistant_loss_mask(&is_asst, &[11, 12, 13, 42, 99])?;

  let near_j = minhash_jaccard_estimate(
    "依据合同条款C209核定云原生算力采购费用84万元",
    "依据合同条款C209核定云原生算力采购费用84万元。",
    3,
  );
  let diff_j = minhash_jaccard_estimate(
    "依据合同条款C209核定云原生算力采购费用84万元",
    "Rust Tokio select cancellation safety benchmark",
    3,
  );
  let vlm_budget = qwen25_vl_visual_tokens(1120, 1344, 32)?;

  Ok(RetrievalCtcCliReport {
    infonce_loss: (loss * 100_000.0).round() / 100_000.0,
    unfiltered_top1_clause: unfiltered
      .first()
      .map(|c| c.clause_id.clone())
      .unwrap_or_default(),
    filtered_top1_clause: filtered
      .first()
      .map(|c| c.clause_id.clone())
      .unwrap_or_default(),
    ctc_log_loss: (ctc_loss * 100_000.0).round() / 100_000.0,
    ctc_decoded,
    clean_mask_audit: clean_mask,
    leaked_mask_audit: leaked_mask,
    minhash_near_dup_jaccard: (near_j * 10_000.0).round() / 10_000.0,
    minhash_distinct_jaccard: (diff_j * 10_000.0).round() / 10_000.0,
    vlm_budget_1120x1344: vlm_budget,
  })
}

fn run_rl_calibration() -> Result<RlCalibrationCliReport> {
  let (dpo_loss, dpo_margin) = dpo_loss_and_margin(-12.4, -18.2, -13.1, -15.2, 0.1);
  let (simpo_loss, _) = simpo_loss_and_margin(-0.32, -0.89, 2.0, 0.5);
  let adv = grpo_group_advantages(&[0.0, 0.0, 0.5, 1.0, 1.0, 0.5])?;
  let adv_mean = adv.iter().sum::<f64>() / (adv.len() as f64);
  let best_adv = adv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  let worst_adv = adv.iter().copied().fold(f64::INFINITY, f64::min);
  let kl = schulman_k3_kl(-1.2, -0.7);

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
  let labels = vec![1, 1, 1, 0, 1, 0, 0, 0, 1, 0];
  let cal = fit_temperature_scaling(&logits, &labels)?;

  Ok(RlCalibrationCliReport {
    rl_alignment: RlAlignmentAudit {
      dpo_loss: (dpo_loss * 100_000.0).round() / 100_000.0,
      dpo_implicit_margin: (dpo_margin * 100_000.0).round() / 100_000.0,
      simpo_loss: (simpo_loss * 100_000.0).round() / 100_000.0,
      grpo_advantage_mean: adv_mean.abs(),
      grpo_best_advantage: (best_adv * 10_000.0).round() / 10_000.0,
      grpo_worst_advantage: (worst_adv * 10_000.0).round() / 10_000.0,
      schulman_k3_kl: (kl * 100_000.0).round() / 100_000.0,
    },
    temperature_calibration: cal,
  })
}

async fn run_bench(fixture_path: &Path, verify_only: bool) -> Result<BenchReport> {
  let (fixture, sha) = load_bridge_fixture_verified(fixture_path)?;

  let t_pack = Instant::now();
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let pack_us = t_pack.elapsed().as_secs_f64() * 1_000_000.0;
  let st_summary = inspect_safetensors_header(&st_bytes)?;

  let candle_engine = Arc::new(CandleDocMindEngine::from_safetensors_bytes(
    &st_bytes,
    &fixture.config,
  )?);
  let burn_engine = BurnDocMindEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

  let c_unmerged = candle_engine.forward_batch(&fixture.test_inputs, false)?;
  let c_merged = candle_engine.forward_batch(&fixture.test_inputs, true)?;
  let c_parity = compute_parity(&c_unmerged, &fixture.pytorch_golden_outputs)?;
  assert_parity_under_threshold("Candle-0.11", &c_parity, 1.0e-5)?;
  let c_merge_err = max_abs_diff_2d(&c_unmerged.raw_logits, &c_merged.raw_logits)?;

  let b_unmerged = burn_engine.forward_batch(&fixture.test_inputs, false)?;
  let b_parity = compute_parity(&b_unmerged, &fixture.pytorch_golden_outputs)?;
  assert_parity_under_threshold("Burn-0.22-Flex", &b_parity, 1.0e-5)?;

  let warmup = if verify_only { 5 } else { 100 };
  let iters = if verify_only { 20_u32 } else { 1_000_u32 };

  let cx = candle_engine.make_input_tensor(&fixture.test_inputs)?;
  for _ in 0..warmup {
    let _ = candle_engine
      .forward_tensor(&cx, true)
      .map_err(|e| DocMindError::Validation(e.to_string()))?;
  }
  let t0 = Instant::now();
  for _ in 0..iters {
    let _ = candle_engine
      .forward_tensor(&cx, true)
      .map_err(|e| DocMindError::Validation(e.to_string()))?;
  }
  let candle_merged_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(iters);

  let t1 = Instant::now();
  for _ in 0..iters {
    let _ = candle_engine
      .forward_tensor(&cx, false)
      .map_err(|e| DocMindError::Validation(e.to_string()))?;
  }
  let candle_unmerged_us = (t1.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(iters);

  let bx = burn_engine.make_input_tensor(&fixture.test_inputs)?;
  for _ in 0..warmup {
    let _ = burn_engine.forward_tensor(bx.clone(), true);
  }
  let t2 = Instant::now();
  for _ in 0..iters {
    let _ = burn_engine.forward_tensor(bx.clone(), true);
  }
  let burn_merged_us = (t2.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(iters);

  let t3 = Instant::now();
  for _ in 0..iters {
    let _ = burn_engine.forward_tensor(bx.clone(), false);
  }
  let burn_unmerged_us = (t3.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(iters);

  let t_cal = Instant::now();
  let _ = run_rl_calibration()?;
  let cal_us = t_cal.elapsed().as_secs_f64() * 1_000_000.0;

  let gw = gateway::run_guarded_audit_gateway(
    Arc::clone(&candle_engine),
    &fixture.test_inputs,
    &fixture.test_gold_grades,
    8,
    4,
  )
  .await?;
  if gw.uncaught_hallucination_leaks != 0 {
    return Err(DocMindError::Validation(
      "gateway leaked adversarial hallucination".to_string(),
    ));
  }

  Ok(BenchReport {
    verify_only,
    fixture_sha256: sha,
    safetensors: st_summary,
    candle_parity_worst_abs_err: c_parity.worst_abs_err,
    burn_parity_worst_abs_err: b_parity.worst_abs_err,
    candle_merged_vs_unmerged_err: c_merge_err,
    safetensors_pack_us: round2(pack_us),
    candle_batch8_merged_us: round2(candle_merged_us),
    candle_batch8_unmerged_us: round2(candle_unmerged_us),
    burn_flex_batch8_merged_us: round2(burn_merged_us),
    burn_flex_batch8_unmerged_us: round2(burn_unmerged_us),
    calibration_fit_us: round2(cal_us),
    gateway_8_requests_us: gw.elapsed_us,
    uncaught_hallucination_leaks: gw.uncaught_hallucination_leaks,
  })
}

fn round2(v: f64) -> f64 {
  (v * 100.0).round() / 100.0
}

fn print_usage() {
  eprintln!(
    "docmind v1.0.0 — Pure-Rust dual-engine fine-tuning bridge & calibrated Jev gateway\n\
     Usage:\n\
       docmind verify-golden [--fixture <path>]\n\
       docmind safetensors-inspect [--fixture <path>]\n\
       docmind memory-budget\n\
       docmind retrieval-ctc\n\
       docmind rl-calibration\n\
       docmind gateway-audit [--fixture <path>]\n\
       docmind bench [--fixture <path>] [--verify-only]"
  );
}

#[tokio::main]
async fn main() {
  if let Err(err) = run_cli().await {
    eprintln!("error: {err}");
    std::process::exit(1);
  }
}

async fn run_cli() -> Result<()> {
  let args: Vec<String> = env::args().skip(1).collect();
  let Some(cmd) = args.first().map(String::as_str) else {
    print_usage();
    return Ok(());
  };
  let rest = &args[1..];
  match cmd {
    "verify-golden" => {
      let rep = run_verify_golden(&parse_fixture_arg(rest))?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "safetensors-inspect" => {
      let (fixture, _) = load_bridge_fixture_verified(&parse_fixture_arg(rest))?;
      let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
      let summary = inspect_safetensors_header(&st_bytes)?;
      println!("{}", serde_json::to_string_pretty(&summary)?);
    }
    "memory-budget" => {
      let rep = run_memory_budget()?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "retrieval-ctc" => {
      let rep = run_retrieval_ctc()?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "rl-calibration" => {
      let rep = run_rl_calibration()?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "gateway-audit" => {
      let (fixture, _) = load_bridge_fixture_verified(&parse_fixture_arg(rest))?;
      let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
      let engine = Arc::new(CandleDocMindEngine::from_safetensors_bytes(
        &st_bytes,
        &fixture.config,
      )?);
      let rep = gateway::run_guarded_audit_gateway(
        engine,
        &fixture.test_inputs,
        &fixture.test_gold_grades,
        8,
        4,
      )
      .await?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "bench" => {
      let verify_only = rest.iter().any(|a| a == "--verify-only");
      let rep = run_bench(&parse_fixture_arg(rest), verify_only).await?;
      println!("{}", serde_json::to_string_pretty(&rep)?);
    }
    "-h" | "--help" | "help" => print_usage(),
    other => {
      print_usage();
      return Err(DocMindError::Validation(format!(
        "unknown subcommand: {other}"
      )));
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn cli_workflows_pass_end_to_end() -> Result<()> {
    let path = default_fixture_path();
    let v = run_verify_golden(&path)?;
    assert!(v.candle_unmerged_parity.worst_abs_err < 1e-5);
    assert!(v.burn_flex_parity.worst_abs_err < 1e-5);
    assert!(v.burn_untransposed_square_drift > 0.1);

    let mem = run_memory_budget()?;
    assert!(mem.qlora_nf4_ckpt.fits_24gib_l4);

    let rc = run_retrieval_ctc()?;
    assert_eq!(rc.unfiltered_top1_clause, "C104-2023-REVOKED");
    assert_eq!(rc.filtered_top1_clause, "C209-2026-ACTIVE");
    assert!(rc.clean_mask_audit.valid_assistant_only);
    assert!(!rc.leaked_mask_audit.valid_assistant_only);

    let rl = run_rl_calibration()?;
    assert!(rl.temperature_calibration.rank_order_preserved);

    let bench = run_bench(&path, true).await?;
    assert_eq!(bench.uncaught_hallucination_leaks, 0);
    Ok(())
  }
}
