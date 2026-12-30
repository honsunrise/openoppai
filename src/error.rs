//! Error types for `openoppai`.

use std::fmt;

/// Structured error returned by OpenOPPAI and NatuPy operations.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum OpenOppaiError {
    /// One or more input arguments fell outside their valid domain or were non-finite.
    InvalidArgument(String),
    /// A caller tried to instantiate NatuPy without confirming adult body usage.
    NotAdult(String),
    /// An embedded binary data table was malformed or missing an expected entry.
    CorruptData(String),
    /// Rendering failed due to invalid dimensions or rasterizer allocation failure.
    RenderFailed(String),
}

impl fmt::Display for OpenOppaiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg)
            | Self::NotAdult(msg)
            | Self::CorruptData(msg)
            | Self::RenderFailed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for OpenOppaiError {}
