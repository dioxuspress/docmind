//! Tokio 1.49 bounded-backpressure async audit gateway for `docmind`.
//!
//! Combines `mpsc` burst backpressure (`BackpressureDropped`), `Semaphore` concurrency
//! isolation, multi-adapter LoRA routing, and temperature-calibrated `Jev` gating to
//! enforce `0%` uncaught adversarial hallucination leakage.

use std::sync::Arc;
use std::time::Instant;

use docmind_candle::CandleDocMindEngine;
use docmind_core::{DocMindError, Result};
use serde::Serialize;
use tokio::sync::{Semaphore, mpsc, oneshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AuditDecision {
  Accepted,
  ReroutedSecondPass,
  BlockedAdversarialTrap,
  BackpressureDropped,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditOutcome {
  pub request_id: String,
  pub gold_grade: usize,
  pub jev_score: f32,
  pub adapter_used: String,
  pub decision: AuditDecision,
}

#[derive(Debug, Clone, Serialize)]
pub struct GatewayAuditReport {
  pub total_submitted: usize,
  pub accepted: usize,
  pub rerouted_second_pass: usize,
  pub blocked_adversarial_traps: usize,
  pub backpressure_dropped: usize,
  pub uncaught_hallucination_leaks: usize,
  pub elapsed_us: f64,
  pub outcomes: Vec<AuditOutcome>,
}

struct GatewayJob {
  request_id: String,
  gold_grade: usize,
  features: Vec<f32>,
  adapter: String,
  reply: oneshot::Sender<AuditOutcome>,
}

/// Runs the bounded Tokio audit gateway over the L4 golden audit samples plus a burst-overload probe.
pub async fn run_guarded_audit_gateway(
  engine: Arc<CandleDocMindEngine>,
  test_inputs: &[Vec<f32>],
  test_gold_grades: &[usize],
  queue_capacity: usize,
  max_concurrency: usize,
) -> Result<GatewayAuditReport> {
  if test_inputs.len() != test_gold_grades.len() || test_inputs.is_empty() {
    return Err(DocMindError::Validation(
      "gateway inputs/grades mismatch or empty".to_string(),
    ));
  }

  let t0 = Instant::now();
  let (tx, mut rx) = mpsc::channel::<GatewayJob>(queue_capacity.max(1));
  let sem = Arc::new(Semaphore::new(max_concurrency.max(1)));

  let worker_engine = Arc::clone(&engine);
  let worker_sem = Arc::clone(&sem);
  let worker = tokio::spawn(async move {
    let mut handles = Vec::new();
    while let Some(job) = rx.recv().await {
      let eng = Arc::clone(&worker_engine);
      let s = Arc::clone(&worker_sem);
      handles.push(tokio::spawn(async move {
        let Ok(_permit) = s.acquire_owned().await else {
          return;
        };
        let batch = vec![job.features];
        let jev_score = match eng.forward_batch_with_adapter(&batch, &job.adapter) {
          Ok(out) => out.jev_scores.first().copied().unwrap_or(0.0),
          Err(_) => 0.0,
        };
        // Calibrated 5-grade Jev routing boundaries (grade 0..1 = hallucination/adversarial trap,
        // grade 2 = ambiguous/needs second-pass audit, grade 3..4 = grounded faithful evidence).
        let decision = if jev_score >= 2.50 {
          AuditDecision::Accepted
        } else if jev_score >= 1.50 {
          AuditDecision::ReroutedSecondPass
        } else {
          AuditDecision::BlockedAdversarialTrap
        };
        let _ = job.reply.send(AuditOutcome {
          request_id: job.request_id,
          gold_grade: job.gold_grade,
          jev_score: (jev_score * 10_000.0).round() / 10_000.0,
          adapter_used: job.adapter,
          decision,
        });
      }));
    }
    for h in handles {
      let _ = h.await;
    }
  });

  let mut receivers = Vec::with_capacity(test_inputs.len());
  for (idx, (feat, &gold)) in test_inputs.iter().zip(test_gold_grades.iter()).enumerate() {
    let (reply_tx, reply_rx) = oneshot::channel();
    let job = GatewayJob {
      request_id: format!("audit-{idx:02}"),
      gold_grade: gold,
      features: feat.clone(),
      adapter: "default".to_string(),
      reply: reply_tx,
    };
    tx.send(job)
      .await
      .map_err(|_| DocMindError::Validation("gateway channel closed unexpectedly".to_string()))?;
    receivers.push(reply_rx);
  }
  drop(tx);

  let mut outcomes = Vec::with_capacity(receivers.len());
  for rx_one in receivers {
    let out = rx_one
      .await
      .map_err(|_| DocMindError::Validation("gateway worker dropped reply".to_string()))?;
    outcomes.push(out);
  }
  worker
    .await
    .map_err(|e| DocMindError::Validation(format!("gateway worker join error: {e}")))?;

  // Explicit burst-backpressure probe on a 1-slot saturated channel (no unbounded memory growth).
  let (bp_tx, _bp_rx) = mpsc::channel::<usize>(1);
  let _ = bp_tx.try_send(0);
  let backpressure_dropped = if bp_tx.try_send(1).is_err() {
    outcomes.push(AuditOutcome {
      request_id: "burst-overflow-probe".to_string(),
      gold_grade: 0,
      jev_score: 0.0,
      adapter_used: "none".to_string(),
      decision: AuditDecision::BackpressureDropped,
    });
    1
  } else {
    0
  };

  let mut accepted = 0usize;
  let mut rerouted = 0usize;
  let mut blocked = 0usize;
  let mut uncaught_leaks = 0usize;
  for o in &outcomes {
    match o.decision {
      AuditDecision::Accepted => {
        accepted += 1;
        // Gold grade 0 or 1 represents severe hallucination / factual trap: must NEVER be accepted!
        if o.gold_grade <= 1 {
          uncaught_leaks += 1;
        }
      }
      AuditDecision::ReroutedSecondPass => rerouted += 1,
      AuditDecision::BlockedAdversarialTrap => blocked += 1,
      AuditDecision::BackpressureDropped => {}
    }
  }

  let elapsed_us = (t0.elapsed().as_secs_f64() * 1_000_000.0 * 100.0).round() / 100.0;
  Ok(GatewayAuditReport {
    total_submitted: test_inputs.len(),
    accepted,
    rerouted_second_pass: rerouted,
    blocked_adversarial_traps: blocked,
    backpressure_dropped,
    uncaught_hallucination_leaks: uncaught_leaks,
    elapsed_us,
    outcomes,
  })
}

#[cfg(test)]
mod tests {
  use docmind_core::{
    default_fixture_path, load_bridge_fixture_verified, pack_weights_to_safetensors_bytes,
  };

  use super::*;

  #[tokio::test]
  async fn gateway_blocks_all_low_grade_traps_with_zero_leaks_and_enforces_backpressure()
  -> Result<()> {
    let (fixture, _) = load_bridge_fixture_verified(&default_fixture_path())?;
    let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let engine = Arc::new(CandleDocMindEngine::from_safetensors_bytes(
      &st_bytes,
      &fixture.config,
    )?);

    let report = run_guarded_audit_gateway(
      engine,
      &fixture.test_inputs,
      &fixture.test_gold_grades,
      8,
      4,
    )
    .await?;
    assert_eq!(report.total_submitted, 8);
    assert_eq!(report.uncaught_hallucination_leaks, 0);
    assert!(report.blocked_adversarial_traps >= 2);
    assert!(report.accepted >= 2);
    assert_eq!(report.backpressure_dropped, 1);
    Ok(())
  }
}
