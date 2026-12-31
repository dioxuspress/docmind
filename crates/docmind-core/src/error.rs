use std::fmt;

pub type Result<T> = std::result::Result<T, DocMindError>;

#[derive(Debug)]
pub enum DocMindError {
  Io(std::io::Error),
  Json(serde_json::Error),
  Safetensors(String),
  Validation(String),
  FixtureTampered {
    expected: String,
    actual: String,
  },
  ParityExceeded {
    engine: String,
    worst: f32,
    limit: f32,
  },
}

impl fmt::Display for DocMindError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Io(e) => write!(f, "I/O error: {e}"),
      Self::Json(e) => write!(f, "JSON parse error: {e}"),
      Self::Safetensors(msg) => write!(f, "SafeTensors error: {msg}"),
      Self::Validation(msg) => write!(f, "validation error: {msg}"),
      Self::FixtureTampered { expected, actual } => {
        write!(
          f,
          "fixture SHA-256 mismatch: expected {expected}, got {actual}"
        )
      }
      Self::ParityExceeded {
        engine,
        worst,
        limit,
      } => {
        write!(
          f,
          "{engine} parity error {worst:.3e} exceeded threshold {limit:.3e}"
        )
      }
    }
  }
}

impl std::error::Error for DocMindError {}

impl From<std::io::Error> for DocMindError {
  fn from(value: std::io::Error) -> Self {
    Self::Io(value)
  }
}

impl From<serde_json::Error> for DocMindError {
  fn from(value: serde_json::Error) -> Self {
    Self::Json(value)
  }
}

impl From<safetensors::SafeTensorError> for DocMindError {
  fn from(value: safetensors::SafeTensorError) -> Self {
    Self::Safetensors(value.to_string())
  }
}
