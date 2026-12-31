//! Pure-Rust, zero-ML, zero-Tokio core for `docmind`.
//!
//! Provides deterministic SafeTensors packing, FIPS-180-4 SHA-256 tamper verification,
//! cross-engine numerical parity auditing, and self-contained fine-tuning math kernels
//! spanning Chapters 01–10 of *Full-Stack Model Fine-Tuning in Practice*.

pub mod digest;
pub mod error;
pub mod finetune_math;
pub mod fixture;

pub use digest::sha256_hex;
pub use error::{DocMindError, Result};
pub use fixture::{
  BridgeConfig, BridgeFixture, EXPECTED_BRIDGE_FIXTURE_SHA256, ForwardOutputs, GoldenOutputs,
  ParityReport, SafetensorsHeaderSummary, TensorHeaderEntry, assert_parity_under_threshold,
  compute_parity, default_fixture_path, flatten_2d, inspect_safetensors_header,
  load_bridge_fixture_verified, max_abs_diff_1d, max_abs_diff_2d,
  pack_weights_to_safetensors_bytes,
};
